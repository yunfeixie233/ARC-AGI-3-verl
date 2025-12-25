# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re
import torch
import numpy as np
from tensordict import TensorDict
from verl import DataProto
from verl.utils.dataset.rl_dataset import collate_fn
from verl.utils.model import compute_position_id_with_mask
import verl.utils.torch_functional as verl_F
from transformers import PreTrainedTokenizer
import uuid
import logging
import random
from collections import Counter
from verl.models.transformers.qwen2_vl import get_rope_index
from agent_system.multi_turn_rollout.utils import process_image, to_list_of_dict, torch_to_numpy, filter_group_data
from agent_system.environments import EnvironmentManagerBase
from typing import List, Dict, Tuple
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto

logger = logging.getLogger(__name__)

class ActionRecorder:
    """
    Records raw text actions for environment replay across training steps.
    Stores minimal action-only data needed to restore environment state.
    """
    def __init__(self):
        self._sequences = {}
    
    def record(self, env_idx: int, text_action: str):
        """
        Record a single text action for an environment.
        
        Parameters:
            env_idx (int): Environment index
            text_action (str): Text action (e.g., "<answer>(10, 20)</answer>")
        """
        if env_idx not in self._sequences:
            self._sequences[env_idx] = []
        self._sequences[env_idx].append(text_action)
    
    def get_sequence(self, env_idx: int) -> List[str]:
        """
        Retrieve action sequence for a specific environment.
        
        Parameters:
            env_idx (int): Environment index
            
        Returns:
            List[str]: List of text actions
        """
        return self._sequences.get(env_idx, [])
    
    def get_all_sequences(self) -> Dict[int, List[str]]:
        """
        Get all environment action sequences.
        
        Returns:
            Dict[int, List[str]]: Dictionary mapping env_idx to action sequences
        """
        return self._sequences
    
    def has_sequences(self) -> bool:
        """
        Check if any actions have been recorded.
        
        Returns:
            bool: True if any actions recorded, False otherwise
        """
        return len(self._sequences) > 0
    
    def num_actions(self, env_idx: int) -> int:
        """
        Count total actions for a specific environment.
        
        Parameters:
            env_idx (int): Environment index
            
        Returns:
            int: Number of recorded actions
        """
        return len(self._sequences.get(env_idx, []))

class TrajectoryCollector:
    def __init__(self, config, tokenizer: PreTrainedTokenizer, processor=None):
        """
        Initialize the TrajectoryProcessor class.
        
        Parameters:
            config: Configuration object containing data processing settings
            tokenizer (PreTrainedTokenizer): Tokenizer for text encoding and decoding
            processor: Image processor for multimodal inputs
        """
        self.config = config
        self.tokenizer = tokenizer
        self.processor = processor
        self.force_text_only = bool(getattr(self.config.env, 'arc_text_only', False))
        
        enable_persistence = self.config.env.get('enable_persistence', False)
        if enable_persistence:
            # With persistence, ActionRecorder is not needed (environments maintain their own state)
            self.action_recorder = None
            logger.info("Environment persistence: enabled (ActionRecorder disabled)")
        else:
            # Without persistence, ActionRecorder can be used for debugging/logging
            self.action_recorder = ActionRecorder()
            logger.info("Environment persistence: disabled (ActionRecorder enabled)")
    
    def _generate_random_valid_actions(self, batch_size: int) -> List[str]:
        """
        Generate random valid text actions for ARC environment.
        
        Generates actions in the format: <answer>(x, y)</answer>
        where x, y are random coordinates in range [0, 63]
        
        Parameters:
            batch_size (int): Number of random actions to generate
            
        Returns:
            List[str]: List of random valid text actions
        """
        random_actions = []
        for _ in range(batch_size):
            x = random.randint(0, 63)
            y = random.randint(0, 63)
            random_actions.append(f"<think>Thinking...</think><answer>({x}, {y})</answer>")
        return random_actions

    def preprocess_single_sample(
        self,
        item: int,
        gen_batch: DataProto,
        obs: Dict,
    ):
        """
        Process a single observation sample, organizing environment observations (text and/or images) 
        into a format processable by the model.
        
        Parameters:
            item (int): Sample index in the batch
            gen_batch (DataProto): Batch data containing original prompts
            obs (Dict): Environment observation, may contain 'text', 'image', 'anchor' keys
        
        Returns:
            dict: Contains processed input data such as input_ids, attention_mask, etc.
        """

        raw_prompt = gen_batch.non_tensor_batch['raw_prompt'][item]
        data_source = gen_batch.non_tensor_batch['data_source'][item]
        
        # Get observation components
        obs_texts = obs['text']
        obs_images = obs.get('image')
        obs_anchors = obs['anchor']
        obs_text = obs_texts[item]
        if obs_images is None:
            obs_image = None
        else:
            obs_image = obs_images[item]
        obs_anchor = obs_anchors[item]
        is_multi_modal = (not self.force_text_only) and (obs_image is not None)

        _obs_anchor = torch_to_numpy(obs_anchor, is_object=True) if isinstance(obs_anchor, torch.Tensor) else obs_anchor

        # Build chat structure
        # obs_content = raw_prompt[0]['content']
        # if '<image>' in obs_content: 
        #     obs_content = obs_content.replace('<image>', '')

        # Build chat structure
        obs_content = obs_text

        
        chat = np.array([{
            "content": obs_content,
            "role": "user",
        }])
        
        # Apply chat template
        prompt_with_chat_template = self.tokenizer.apply_chat_template(
            chat,
            add_generation_prompt=True,
            tokenize=False
        )
        
        # Initialize return dict
        row_dict = {}
        
        # Process multimodal data
        if is_multi_modal:
            # Replace image placeholder with vision tokens
            raw_prompt = prompt_with_chat_template.replace('<image>', '<|vision_start|><|image_pad|><|vision_end|>')
            row_dict['multi_modal_data'] = {'image': [process_image(obs_image)]}
            image_inputs = self.processor.image_processor(row_dict['multi_modal_data']['image'], return_tensors='pt')
            image_grid_thw = image_inputs['image_grid_thw']
            row_dict['multi_modal_inputs'] = {key: val for key, val in image_inputs.items()}
            merge_length = self.processor.image_processor.merge_size**2
            index = 0
            while '<image>' in prompt_with_chat_template:
                prompt_with_chat_template = prompt_with_chat_template.replace(
                    '<image>',
                    '<|vision_start|>' + '<|placeholder|>' * (image_grid_thw[index].prod() // merge_length) +
                    '<|vision_end|>',
                    1,
                )
                index += 1

            prompt_with_chat_template = prompt_with_chat_template.replace('<|placeholder|>',
                                                                            self.processor.image_token)
        else:
            raw_prompt = prompt_with_chat_template
        
        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(prompt=prompt_with_chat_template,
                                                                            tokenizer=self.tokenizer,
                                                                            max_length=self.config.data.max_prompt_length,
                                                                            pad_token_id=self.tokenizer.pad_token_id,
                                                                            left_pad=True,
                                                                            truncation=self.config.data.truncation,)
        
        

        if is_multi_modal:

            position_ids = [
                get_rope_index(
                    self.processor,
                    input_ids=input_ids[0],
                    image_grid_thw=image_grid_thw,
                    attention_mask=attention_mask[0],
                )
              ]  # (1, 3, seq_len)
        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.config.data.max_prompt_length:
            if self.config.data.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.config.data.max_prompt_length :]
            elif self.config.data.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.config.data.max_prompt_length]
            elif self.config.data.truncation == "middle":
                left_half = self.config.data.max_prompt_length // 2
                right_half = self.config.data.max_prompt_length - left_half
                raw_prompt_ids = raw_prompt_ids[:left_half] + raw_prompt_ids[-right_half:]
            elif self.config.data.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.config.data.max_prompt_length}.")

        # Build final output dict
        row_dict.update({
            'input_ids': input_ids[0],
            'attention_mask': attention_mask[0],
            'position_ids': position_ids[0],
            'raw_prompt_ids': raw_prompt_ids,
            'anchor_obs': _obs_anchor,
            'index': item,
            'data_source': data_source,
            'obs_image': obs_image  # Store raw image for wandb logging
        })

        if hasattr(self.config.data, 'return_raw_chat') and self.config.data.return_raw_chat:
            row_dict['raw_prompt'] = chat.tolist()
        
        return row_dict

    def preprocess_batch(
        self,
        gen_batch: DataProto, 
        obs: Dict, 
    ) -> DataProto:
        """
        Process a batch of observation samples, converting environment observations into model-processable format.
        
        Parameters:
            gen_batch (DataProto): Batch data containing original prompts
            obs (Dict): Environment observation dictionary
                - 'text' (None or List[str]): Text observation data
                - 'image' (np.ndarray or torch.Tensor): Image observation data
                - 'anchor' (None or Any): Anchor observation without any histories or additional info. (for GiGPO only).
        
        Returns:
            DataProto: Contains processed batch data with preserved metadata
        """
        batch_size = len(gen_batch.batch['input_ids'])
        processed_samples = []
        
        # Process each sample in parallel
        for item in range(batch_size):
            # Extract per-sample observations
            processed = self.preprocess_single_sample(
                item=item,
                gen_batch=gen_batch,
                obs=obs,
            )
            processed_samples.append(processed)
        
        # Aggregate batch data
        batch = collate_fn(processed_samples)
        
        # Create DataProto with preserved metadata
        new_batch = DataProto.from_single_dict(
            data=batch,
            meta_info=gen_batch.meta_info
        )

        return new_batch

    def _log_trajectories_to_wandb(
        self,
        total_batch_list,  # Can be List[List[Dict]] or List[Dict] depending on sampling method
        total_infos,       # Can be List[List[Dict]] or empty list
        episode_rewards: np.ndarray,
        episode_lengths: np.ndarray,
        success: Dict[str, np.ndarray],
        traj_uid: np.ndarray,
        global_step: int = 0,
    ):
        """
        Log detailed step-by-step trajectories to wandb.
        Each row in the table represents one step in a trajectory.
        
        Logging behavior:
        - Vanilla mode: Called ONCE per training step (one batch collection)
        - Dynamic mode: Called MULTIPLE TIMES per training step (once per batch collection)
          If the dynamic loop runs multiple times, each batch logs separately.
          WARNING: Multiple logs with same global_step may overwrite each other in wandb.
        
        Parameters:
            total_batch_list: Trajectory data - List[List[Dict]] (nested structure for both modes)
            total_infos: Environment info - List[List[Dict]] for vanilla, empty list for dynamic
            episode_rewards: Final rewards for each trajectory
            episode_lengths: Length of each trajectory
            success: Success metrics for each trajectory
            traj_uid: Trajectory unique identifiers
            global_step: Current training step
        """
        import wandb
        
        # Check if wandb is initialized - MUST be initialized for trajectory logging
        if not hasattr(wandb, 'run'):
            raise AttributeError(f"wandb module has no attribute 'run'. Check wandb installation.")
        
        if wandb.run is None:
            raise RuntimeError(f"wandb is not initialized but trajectory logging was called at step {global_step}. "
                             f"Ensure trainer.logger=['wandb'] or ['console','wandb'] in config.")
        
        # Check if batch list is empty - this should never happen, raise error
        if len(total_batch_list) == 0 or len(episode_rewards) == 0:
            raise ValueError(f"Empty trajectory data at step {global_step}. total_batch_list length: {len(total_batch_list)}, episode_rewards length: {len(episode_rewards)}")
        
        # Both vanilla and dynamic modes now use nested structure List[List[Dict]]
        # Always use _prepare_nested_trajectories
        step_data = self._prepare_nested_trajectories(total_batch_list, total_infos, 
                                     episode_rewards, episode_lengths, success, 
                                     traj_uid, global_step)
        # Check if step_data is empty - can happen if all steps used fallback (off-policy)
        # This indicates model is not producing valid output format - warn and skip logging
        if len(step_data) == 0:
            logger.warning(f"No active trajectory steps to log at step {global_step}. "
                          f"All {len(total_batch_list)} trajectories have inactive masks (all fallback). "
                          f"Model may not be producing valid output format.")
            # Log minimal metrics to track this issue
            wandb.log({
                f"rollout_stats/all_fallback_step": 1,
                f"rollout_stats/total_rollouts": len(total_batch_list)
            }, step=global_step)
            return
        
        # Create wandb table with step data (one row per step)
        columns = ["trajectory_id", "training_step", "step_number", "prompt", "action", 
                  "reward", "episode_length", "success_metrics", "image"]
        table = wandb.Table(columns=columns, data=step_data)
        
        # Compute additional statistics: count trajectories by score
        # Two types of metrics:
        # 1. total_reward: Sum of reward deltas (episode_rewards) - works correctly with persistence
        # 2. max_level: Final absolute score from environment - new metric for persistence mode
        total_reward_counts = {}
        max_level_counts = {}
        first_reward_one_steps = []
        
        for traj_idx, trajectory_steps in enumerate(total_batch_list):
            if len(trajectory_steps) == 0:
                continue
            
            # Metric 1: Count by total reward (sum of deltas across trajectory)
            # episode_rewards[traj_idx] = sum of all reward deltas
            # This correctly represents score improvement regardless of starting score
            total_reward = int(episode_rewards[traj_idx])
            if total_reward not in total_reward_counts:
                total_reward_counts[total_reward] = 0
            total_reward_counts[total_reward] += 1
            
            # Metric 2: Count by final absolute score (max level achieved)
            # Use final_score_this_traj from success dict (populated by env manager)
            # This shows what level the environment reached
            # Some envs (e.g. webshop) may populate this, others may not
            if 'final_score_this_traj' in success:
                final_absolute_score = int(success['final_score_this_traj'][traj_idx])
                if final_absolute_score not in max_level_counts:
                    max_level_counts[final_absolute_score] = 0
                max_level_counts[final_absolute_score] += 1
            
            # Track first step where reward = 1 (for backward compatibility)
            if episode_rewards[traj_idx] == 1:
                for step_idx, step_dict in enumerate(trajectory_steps):
                    step_reward = self._safe_convert(step_dict['rewards'])
                    if step_reward == 1:
                        first_reward_one_steps.append(step_idx)
                        break
        
        # Compute average step number for first reward=1
        avg_first_reward_step = np.mean(first_reward_one_steps) if len(first_reward_one_steps) > 0 else 0.0
        
        # Build wandb log dict with score counts
        log_dict = {
            f"trajectory_steps_{global_step:04d}": table,
            f"rollout_stats/avg_first_reward_one_step": avg_first_reward_step,
            f"rollout_stats/total_rollouts": len(total_batch_list)
        }
        
        # Add counts for total reward (delta from start to finish)
        for score, count in total_reward_counts.items():
            log_dict[f"rollout_stats/num_traj_total_reward_{score}"] = count
        
        # Add counts for max level (final absolute score)
        for score, count in max_level_counts.items():
            log_dict[f"rollout_stats/num_traj_max_level_{score}"] = count
        
        # Log to wandb
        wandb.log(log_dict, step=global_step)

    def _safe_convert(self, value):
        """Convert numpy/tensor types to JSON-serializable types."""
        if isinstance(value, np.ndarray):
            return value.tolist()
        elif isinstance(value, (np.integer, np.floating)):
            return value.item()
        elif hasattr(value, 'cpu'):  # torch tensor
            return value.cpu().numpy().tolist()
        else:
            return value

    def _grid_to_hashable(self, grid) -> Tuple:
        """
        Convert a grid (2D array) to a hashable format (tuple of tuples).
        
        Args:
            grid: 2D array (numpy array or list of lists)
            
        Returns:
            Tuple of tuples representing the grid
        """
        if isinstance(grid, np.ndarray):
            grid_list = grid.tolist()
        else:
            grid_list = grid
        
        # Handle 3D array case (take first frame)
        if grid_list and isinstance(grid_list[0], list) and grid_list[0] and isinstance(grid_list[0][0], list):
            grid_list = grid_list[0]
        
        return tuple(tuple(row) for row in grid_list)

    def _compute_state_diversity(self, envs: EnvironmentManagerBase, mode: str = "action_history") -> Tuple[int, Dict[str, int]]:
        """
        Compute state diversity across all environments at the current step.
        
        Supports:
        - ALFWorld: Uses get_state_representations() for (gamefile, action_history) or (gamefile, observation) tuples
        - ARC-AGI: Uses current_obs grids converted to hashable tuples
        
        Args:
            envs: Environment manager containing current observations
            mode: "action_history" (default) or "observation" - only applies to ALFWorld
            
        Returns:
            Tuple of (k, frequency_dict) where:
                - k: Number of unique states
                - frequency_dict: Dict mapping state_label (e.g., "State_0") to count
        """
        # Check for ALFWorld-specific method first
        if hasattr(envs, 'get_state_representations'):
            hashable_states = envs.get_state_representations(mode=mode)
            if not hashable_states:
                return 0, {}
        elif hasattr(envs, 'current_obs'):
            # ARC-AGI grid-based approach
            grids = []
            for obs in envs.current_obs:
                if isinstance(obs, dict) and 'grid' in obs:
                    grid = obs['grid']
                else:
                    grid = obs
                grids.append(grid)
            hashable_states = [self._grid_to_hashable(g) for g in grids]
        else:
            return 0, {}
        
        # Count occurrences of each unique state
        state_counts = Counter(hashable_states)
        
        # Number of unique states
        k = len(state_counts)
        
        # Create frequency dict with state indices as keys
        # Sort by count (descending) for consistent ordering
        sorted_states = sorted(state_counts.items(), key=lambda x: -x[1])
        frequency_dict = {"State_{}".format(i): count for i, (_, count) in enumerate(sorted_states)}
        
        return k, frequency_dict

    def _log_state_diversity_to_wandb(
        self,
        k: int,
        frequency_dict: Dict[str, int],
        global_step: int,
        suffix: str = ""
    ):
        """
        Log state diversity metrics to wandb.
        
        Creates a bar chart showing the frequency distribution of unique states
        and logs k (number of unique states) as a scalar metric.
        
        Args:
            k: Number of unique states
            frequency_dict: Dict mapping state_label to count
            global_step: Current training step
            suffix: Optional suffix for metric names (e.g., "_by_obs", "_by_action")
        """
        import wandb
        
        # Check if wandb is initialized
        if not hasattr(wandb, 'run') or wandb.run is None:
            logger.warning("wandb not initialized, skipping state diversity logging at step {}".format(global_step))
            return
        
        # Create bar chart data
        data = [[label, count] for label, count in frequency_dict.items()]
        table = wandb.Table(data=data, columns=["state", "count"])
        
        # Create bar plot
        bar_plot = wandb.plot.bar(
            table=table,
            label="state",
            value="count",
            title="State Diversity{} at Step {} (k={})".format(suffix, global_step, k)
        )
        
        # Log metrics with suffix
        metric_name = "rollout_stats/num_unique_states{}".format(suffix)
        chart_name = "state_diversity{}_step_{:04d}".format(suffix, global_step)
        wandb.log({
            chart_name: bar_plot,
            metric_name: k
        }, step=global_step)

    def _prepare_nested_trajectories(self, total_batch_list, total_infos, 
                                 episode_rewards, episode_lengths, success, 
                                 traj_uid, global_step):
        """Prepare step data from vanilla sampling for wandb logging (one row per step)."""
        import wandb
        
        step_data = []
        
        for traj_idx, trajectory_steps in enumerate(total_batch_list):
            if len(trajectory_steps) == 0:
                continue
            
            # Add each step in the trajectory as a separate row
            for step_idx, step_dict in enumerate(trajectory_steps):
                # Extract step information
                step_reward = self._safe_convert(step_dict['rewards'])
                is_active = bool(step_dict['active_masks'])
                
                # Skip inactive steps
                if not is_active:
                    continue
                
                # Decode text action and prompt
                action_text = self.tokenizer.decode(step_dict['responses'], skip_special_tokens=True)
                prompt_text = self.tokenizer.decode(step_dict['input_ids'], skip_special_tokens=True)
                
                # Get image observation
                obs_image = step_dict.get('obs_image', None)
                wandb_image = wandb.Image(obs_image) if obs_image is not None else None
                
                # Format success metrics
                # Note: Some arrays in success dict may have fewer elements than batch_size
                # (e.g., task-specific success rates in ALFWorld only have entries for matching tasks)
                # These task-specific arrays are NOT indexed by trajectory, so we skip them.
                # Only include metrics that have one entry per trajectory (len == batch_size).
                batch_size = len(total_batch_list)
                success_metrics = []
                for k, v in success.items():
                    if isinstance(v, np.ndarray):
                        if len(v) == batch_size:
                            value = float(v[traj_idx])
                            success_metrics.append(f"{k}: {value:.4f}")
                        # Skip task-specific metrics that don't align with trajectory indices
                    else:
                        value = float(v)
                        success_metrics.append(f"{k}: {value:.4f}")
                success_metrics_str = ", ".join(success_metrics)
                
                # Create table row for this step
                step_data.append([
                    str(traj_uid[traj_idx]),  # trajectory_id
                    global_step,  # training_step
                    step_idx,  # step_number
                    prompt_text,  # prompt
                    action_text,  # action
                    float(step_reward),  # reward
                    float(episode_lengths[traj_idx]),  # episode_length
                    success_metrics_str,  # success_metrics
                    wandb_image  # image
                ])
        
        return step_data

    def _prepare_flat_trajectories(self, total_batch_list, episode_rewards, 
                               episode_lengths, success, traj_uid, global_step):
        """Prepare step data from dynamic sampling for wandb logging (one row per step)."""
        import wandb
        
        step_data = []
        
        # Group steps by trajectory_uid
        traj_steps = {}
        for step_dict in total_batch_list:
            step_traj_uid = step_dict['traj_uid']
            if step_traj_uid not in traj_steps:
                traj_steps[step_traj_uid] = []
            traj_steps[step_traj_uid].append(step_dict)
        
        # Create step records (one row per step)
        for traj_idx in range(len(episode_rewards)):
            current_traj_uid = traj_uid[traj_idx]
            trajectory_steps = traj_steps.get(current_traj_uid, [])
            
            # Sort steps by step order if available
            trajectory_steps.sort(key=lambda x: x.get('step_idx', 0))
            
            # Add each step as a separate row
            for step_idx, step_dict in enumerate(trajectory_steps):
                if not step_dict.get('active_masks', True):
                    continue  # Skip inactive steps
                    
                # Extract step information
                step_reward = self._safe_convert(step_dict.get('rewards', 0.0))
                
                # Decode text action and prompt
                action_text = self.tokenizer.decode(step_dict['responses'], skip_special_tokens=True)
                prompt_text = self.tokenizer.decode(step_dict['input_ids'], skip_special_tokens=True)
                
                # Get image observation
                obs_image = step_dict.get('obs_image', None)
                wandb_image = wandb.Image(obs_image) if obs_image is not None else None
                
                # Format success metrics
                # Note: Some arrays in success dict may have fewer elements than batch_size
                # (e.g., task-specific success rates in ALFWorld only have entries for matching tasks)
                # These task-specific arrays are NOT indexed by trajectory, so we skip them.
                # Only include metrics that have one entry per trajectory (len == batch_size).
                batch_size = len(episode_rewards)
                success_metrics = []
                for k, v in success.items():
                    if isinstance(v, np.ndarray):
                        if len(v) == batch_size:
                            value = float(v[traj_idx])
                            success_metrics.append(f"{k}: {value:.4f}")
                        # Skip task-specific metrics that don't align with trajectory indices
                    else:
                        value = float(v)
                        success_metrics.append(f"{k}: {value:.4f}")
                success_metrics_str = ", ".join(success_metrics)
                
                # Create table row for this step
                step_data.append([
                    str(current_traj_uid),  # trajectory_id
                    global_step,  # training_step
                    step_idx,  # step_number
                    prompt_text,  # prompt
                    action_text,  # action
                    float(step_reward),  # reward
                    float(episode_lengths[traj_idx]),  # episode_length
                    success_metrics_str,  # success_metrics
                    wandb_image  # image
                ])
        
        return step_data

    
    def gather_rollout_data(
            self,
            total_batch_list: List[List[Dict]],
            episode_rewards: np.ndarray,
            episode_lengths: np.ndarray,
            success: Dict[str, np.ndarray],
            traj_uid: np.ndarray,
            tool_callings: np.ndarray,
            ) -> DataProto:
        """
        Collect and organize trajectory data, handling batch size adjustments to meet parallel training requirements.
        
        Parameters:
            total_batch_list (List[List[Dict]): List of trajectory data for each environment
            episode_rewards (np.ndarray): Total rewards for each environment
            episode_lengths (np.ndarray): Total steps for each environment
            success (Dict[str, np.ndarray]): Success samples for each environment
            traj_uid (np.ndarray): Trajectory unique identifiers
            tool_callings (np.ndarray): Number of tool callings for each environment
        Returns:
            DataProto: Collected and organized trajectory data, or None if empty
        """
        batch_size = len(total_batch_list)
        
        if batch_size == 0:
            logger.warning("gather_rollout_data received empty batch list")
            return None

        success_rate = {}
        scalar_metrics = {'no_change_ratio', 'no_change_frames_total', 'total_frames'}
        for key, value in success.items():
            if key in scalar_metrics:
                # Scalar metrics are already aggregated, don't take mean
                success_rate[key] = value
            else:
                # For per-trajectory arrays, compute mean
                success_rate[key] = np.mean(value)
        
        effective_batch = []
        for bs in range(batch_size):
            # sum the rewards for each data in total_batch_list[bs]
            for data in total_batch_list[bs]:
                assert traj_uid[bs] == data['traj_uid'], "data is not from the same trajectory"
                if data['active_masks']:
                    # episode_rewards
                    data['episode_rewards'] = episode_rewards[bs]
                    # episode_lengths
                    data['episode_lengths'] = episode_lengths[bs]
                    # tool_callings
                    data['tool_callings'] = tool_callings[bs]
                    # success_rate
                    for key, value in success_rate.items():
                        data[key] = value

                    effective_batch.append(data)
            
        # Check if effective_batch is empty (all inactive masks)
        if len(effective_batch) == 0:
            logger.warning("gather_rollout_data: all samples have inactive masks, returning None")
            return None
        
        # Convert trajectory data to DataProto format
        gen_batch_output = DataProto.from_single_dict(
            data=collate_fn(effective_batch)
        )
        return gen_batch_output

    def _execute_step_with_retry(
            self,
            batch_input_padded: DataProto,
            actor_rollout_wg,
            pad_size: int,
            batch: DataProto,
            batch_input: DataProto,
            uid_batch: np.ndarray,
            traj_uid: np.ndarray,
            envs,
            gen_batch: DataProto,
            obs: Dict,
            previous_text_action: List[str] = None,
            max_attempts: int = 3,
            ) -> tuple:
        """
        Execute a complete step (generation + projection + env.step) with per-environment fallback.
        
        Per-environment fallback design:
        - Format errors (missing <think> block, invalid coordinates) are handled per-environment
        - The projection function returns fallback actions for invalid inputs (doesn't raise)
        - Only environments with invalid actions are marked as fallback (off-policy)
        - Valid environments proceed normally with their model-generated actions
        
        No-change retry design:
        - After env.step(), check if any environment has no_change_detected=True
        - For those environments, add feedback to observation and retry generation
        - Controlled by algorithm.enable_no_change_retry and algorithm.max_no_change_retry_attempts
        
        Retry logic is still used for actual API/network errors that affect the whole batch.
        
        Parameters:
            batch_input_padded: Padded batch input for generation
            actor_rollout_wg: Actor rollout worker group
            pad_size: Padding size for unpadding
            batch: Current batch data (fresh from preprocess_batch, not reused across steps)
            batch_input: Batch input containing input_ids, attention_mask, position_ids
            uid_batch: Batch UIDs
            traj_uid: Trajectory UIDs
            envs: Environment manager
            gen_batch: Original generation batch (needed for re-preprocessing on retry)
            obs: Current observations (needed for re-preprocessing on retry)
            previous_text_action: Previous step's text actions (unused in per-env fallback design)
            max_attempts: Maximum retry attempts for API/network errors
        
        Returns:
            tuple: (batch, next_obs, rewards, dones, infos)
        """
        batch_size = len(uid_batch)
        attempt = 0
        last_exception = None
        
        logger.warning(f"[NO_CHANGE_RETRY] _execute_step_with_retry called, batch_size={batch_size}")
        
        # Get no-change retry config (use hasattr + direct access like other config reads)
        if hasattr(self.config.algorithm, 'enable_no_change_retry'):
            enable_no_change_retry = self.config.algorithm.enable_no_change_retry
        else:
            enable_no_change_retry = False
        
        if hasattr(self.config.algorithm, 'max_no_change_retry_attempts'):
            max_no_change_retry_attempts = self.config.algorithm.max_no_change_retry_attempts
        else:
            max_no_change_retry_attempts = 1
        
        # Debug: log config values (use warning level for visibility in Ray workers)
        logger.warning(
            f"[NO_CHANGE_RETRY] Config: enable={enable_no_change_retry}, "
            f"max_attempts={max_no_change_retry_attempts}, "
            f"has_enable_attr={hasattr(self.config.algorithm, 'enable_no_change_retry')}, "
            f"has_max_attr={hasattr(self.config.algorithm, 'max_no_change_retry_attempts')}"
        )
        
        # Track current batch_input_padded and pad_size (may be updated during no-change retry)
        current_batch_input_padded = batch_input_padded
        current_pad_size = pad_size
        current_batch = batch
        current_obs = obs
        
        while attempt < max_attempts:
            attempt += 1
            
            # Generate sequences (first attempt for all envs)
            batch_output_padded = actor_rollout_wg.generate_sequences(current_batch_input_padded)
            batch_output = unpad_dataproto(batch_output_padded, pad_size=current_pad_size)
            
            # Clone batch for this attempt
            batch_result = DataProto()
            batch_result.batch = current_batch.batch.clone() if current_batch.batch is not None else None
            batch_result.non_tensor_batch = {}
            for k, v in current_batch.non_tensor_batch.items():
                if isinstance(v, np.ndarray):
                    batch_result.non_tensor_batch[k] = v.copy()
                else:
                    batch_result.non_tensor_batch[k] = v
            batch_result.meta_info = current_batch.meta_info
            
            # Add metadata to batch
            batch_result.non_tensor_batch['uid'] = uid_batch
            batch_result.non_tensor_batch['traj_uid'] = traj_uid
            batch_result = batch_result.union(batch_output)
            
            # Decode to text actions
            text_actions = self.tokenizer.batch_decode(batch_result.batch['responses'], skip_special_tokens=True)
            
            # Execute in environment (batch step for first attempt)
            # Per-environment fallback: projection now handles invalid actions internally
            # It returns fallback actions for invalid inputs and marks them in infos
            next_obs, rewards, dones, infos = envs.step(text_actions)
            
            # No-change retry loop: only retry specific envs that had no change
            if enable_no_change_retry:
                # Convert to lists for per-env updates, ensuring text values are Python strings
                next_obs_list = {}
                for k, v in next_obs.items():
                    if isinstance(v, (list, np.ndarray)):
                        if k == 'text':
                            next_obs_list[k] = [str(item) for item in v]
                        else:
                            next_obs_list[k] = list(v)
                    else:
                        next_obs_list[k] = v
                rewards_list = list(rewards) if hasattr(rewards, '__iter__') else [rewards]
                dones_list = list(dones) if hasattr(dones, '__iter__') else [dones]
                infos_list = list(infos)
                
                # Debug: log initial no_change status before retry loop
                initial_no_change_count = sum(
                    1 for info in infos_list 
                    if isinstance(info, dict) and info.get('no_change_detected', False)
                )
                logger.warning(
                    f"[NO_CHANGE_RETRY] Initial check: {initial_no_change_count}/{batch_size} envs have no_change_detected=True, "
                    f"loop range=range(1, {max_no_change_retry_attempts})"
                )
                
                for no_change_attempt in range(1, max_no_change_retry_attempts):
                    # Check which envs have no_change
                    no_change_flags = np.array([
                        info.get('no_change_detected', False) if isinstance(info, dict) else False
                        for info in infos_list
                    ], dtype=bool)
                    
                    num_no_change = np.sum(no_change_flags)
                    if num_no_change == 0:
                        break  # All envs had change, no more retries needed
                    
                    logger.warning(
                        f"[NO_CHANGE_RETRY] Retry {no_change_attempt}/{max_no_change_retry_attempts - 1}: "
                        f"{num_no_change}/{batch_size} envs had no frame change, retrying those envs only..."
                    )
                    
                    # Add feedback to observations for no_change envs only
                    # Deep copy and ensure text values are proper Python strings
                    retry_obs = {}
                    for k, v in next_obs_list.items():
                        if isinstance(v, (list, np.ndarray)):
                            if k == 'text':
                                # Ensure text elements are Python strings
                                retry_obs[k] = [str(item) for item in v]
                            else:
                                retry_obs[k] = list(v)
                        else:
                            retry_obs[k] = v
                    
                    for i in range(batch_size):
                        if no_change_flags[i]:
                            action_text = text_actions[i]
                            answer_match = re.search(r'<answer>(.*?)</answer>', action_text, re.DOTALL)
                            if answer_match:
                                coord_str = answer_match.group(1).strip()
                            else:
                                coord_str = action_text[:50]
                            
                            feedback = (
                                f"\n# WARNING: PREVIOUS ACTION HAD NO EFFECT\n"
                                f"Your previous action {coord_str} did not change the game state. "
                                f"The grid remained unchanged. Please choose a DIFFERENT interactive component.\n\n"
                            )
                            retry_obs['text'][i] = feedback + retry_obs['text'][i]
                            
                            # Debug: log the feedback being added (first 200 chars of modified prompt)
                            if i == 0:  # Only log for first env to avoid spam
                                logger.warning(
                                    f"[NO_CHANGE_RETRY] Feedback added to env {i}, "
                                    f"prompt starts with: {retry_obs['text'][i][:200]}..."
                                )
                    
                    # Re-preprocess with modified observations
                    current_obs = retry_obs
                    current_batch = self.preprocess_batch(gen_batch=gen_batch, obs=current_obs)
                    
                    batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                    non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
                    if "multi_modal_data" in current_batch.non_tensor_batch:
                        non_tensor_batch_keys_to_pop.append("multi_modal_data")
                    if "raw_prompt" in current_batch.non_tensor_batch:
                        non_tensor_batch_keys_to_pop.append("raw_prompt")
                    if "tools_kwargs" in current_batch.non_tensor_batch:
                        non_tensor_batch_keys_to_pop.append("tools_kwargs")
                    
                    batch_input_new = current_batch.pop(
                        batch_keys=batch_keys_to_pop,
                        non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                    )
                    batch_input_new.meta_info = gen_batch.meta_info
                    
                    current_batch_input_padded, current_pad_size = pad_dataproto_to_divisor(
                        batch_input_new, actor_rollout_wg.world_size
                    )
                    
                    # Re-generate for all (model works on batch)
                    batch_output_padded = actor_rollout_wg.generate_sequences(current_batch_input_padded)
                    batch_output = unpad_dataproto(batch_output_padded, pad_size=current_pad_size)
                    
                    # Decode new text actions
                    new_responses = batch_output.batch['responses']
                    new_text_actions = self.tokenizer.batch_decode(new_responses, skip_special_tokens=True)
                    
                    # Debug: log new action for first no_change env
                    for debug_i in range(batch_size):
                        if no_change_flags[debug_i]:
                            old_action = text_actions[debug_i]
                            new_action = new_text_actions[debug_i]
                            # Extract answer parts for comparison
                            old_match = re.search(r'<answer>(.*?)</answer>', old_action, re.DOTALL)
                            new_match = re.search(r'<answer>(.*?)</answer>', new_action, re.DOTALL)
                            old_coord = old_match.group(1).strip() if old_match else "N/A"
                            new_coord = new_match.group(1).strip() if new_match else "N/A"
                            logger.warning(
                                f"[NO_CHANGE_RETRY] Env {debug_i}: old_action={old_coord}, new_action={new_coord}, "
                                f"same={old_coord == new_coord}"
                            )
                            break  # Only log first one
                    
                    # Step ONLY the no_change envs using per-env stepping
                    for i in range(batch_size):
                        if no_change_flags[i]:
                            # Use step_single_env_with_memory for this env only
                            # Note: This returns RAW observation, not formatted
                            raw_obs_i, reward_i, done_i, info_i = envs.step_single_env_with_memory(
                                env_id=i,
                                text_action=new_text_actions[i],
                                record_to_synchronizer=True
                            )
                            
                            # Format the single observation to match batch format
                            # The batch format is {'text': [...], 'image': [...], 'anchor': [...]}
                            # We need to get the formatted observation for this single env
                            formatted_obs_i = envs._format_observations([raw_obs_i], [info_i])
                            
                            # Update results for this env with formatted observation
                            for k in next_obs_list:
                                if isinstance(next_obs_list[k], list):
                                    # Extract the single formatted value (index 0 since we passed single-item list)
                                    val = formatted_obs_i[k][0] if k in formatted_obs_i else None
                                    if k == 'text':
                                        next_obs_list[k][i] = str(val) if val is not None else val
                                    else:
                                        next_obs_list[k][i] = val
                            
                            rewards_list[i] = reward_i
                            dones_list[i] = done_i
                            
                            # step_single_env_with_memory returns raw info without these fields
                            # Add them to maintain consistency with batch step() output
                            info_i['executed_action'] = new_text_actions[i]
                            info_i['is_action_valid'] = True  # Retry actions are valid format
                            info_i['projection_error'] = None
                            info_i['used_fallback_action'] = False
                            
                            infos_list[i] = info_i
                            # Update text_actions for next potential retry iteration
                            text_actions[i] = new_text_actions[i]
                
                # Convert back to original format, ensuring text values are Python strings
                next_obs = {}
                for k, v in next_obs_list.items():
                    if k == 'text' and isinstance(v, list):
                        # Ensure all text values are Python strings
                        next_obs[k] = [str(item) if item is not None else item for item in v]
                    else:
                        next_obs[k] = v
                rewards = np.array(rewards_list) if isinstance(rewards, np.ndarray) else rewards_list
                dones = np.array(dones_list) if isinstance(dones, np.ndarray) else dones_list
                infos = infos_list
            
            # Extract per-environment fallback info
            # 'used_fallback_action' in info indicates if projection failed and fallback was used
            is_fallback_per_env = np.array([
                info.get('used_fallback_action', False) if isinstance(info, dict) else False
                for info in infos
            ], dtype=bool)
            
            num_fallback = np.sum(is_fallback_per_env)
            num_valid = batch_size - num_fallback
            
            # Log per-environment fallback stats
            if num_fallback > 0:
                error_messages = [
                    info.get('projection_error', 'Unknown error') 
                    for info, is_fb in zip(infos, is_fallback_per_env) 
                    if is_fb
                ]
                unique_errors = list(set(error_messages))
                logger.warning(
                    f"Per-env fallback: {num_fallback}/{batch_size} envs used fallback actions. "
                    f"Valid: {num_valid}. Errors: {unique_errors[:3]}..."  # Show first 3 unique errors
                )
            else:
                logger.info(f"Step execution succeeded: all {batch_size} envs produced valid actions")
            
            # Store executed actions
            executed_actions_available = all(isinstance(info, dict) and 'executed_action' in info for info in infos)
            if executed_actions_available:
                batch_result.non_tensor_batch['executed_actions'] = np.array(
                    [info['executed_action'] for info in infos],
                    dtype=object
                )
            
            # Mark only environments that used fallback as inactive (off-policy)
            # Environments with valid actions remain active for training
            batch_result.non_tensor_batch['is_fallback_action'] = is_fallback_per_env
            
            return batch_result, next_obs, rewards, dones, infos
        
        # This should rarely be reached now since format errors are handled per-env
        # Only API/network errors would cause all attempts to fail
        logger.error(f"All {max_attempts} step execution attempts failed: {last_exception}")
        
        # Emergency fallback: generate random valid actions for all
        fallback_text_actions = self._generate_random_valid_actions(batch_size)
        
        # Clone batch
        batch_fallback = DataProto()
        batch_fallback.batch = batch.batch.clone() if batch.batch is not None else None
        batch_fallback.non_tensor_batch = {}
        for k, v in batch.non_tensor_batch.items():
            if isinstance(v, np.ndarray):
                batch_fallback.non_tensor_batch[k] = v.copy()
            else:
                batch_fallback.non_tensor_batch[k] = v
        batch_fallback.meta_info = batch.meta_info
        
        batch_fallback.non_tensor_batch['uid'] = uid_batch
        batch_fallback.non_tensor_batch['traj_uid'] = traj_uid
        
        # Execute with fallback actions
        next_obs, rewards, dones, infos = envs.step(fallback_text_actions)
        
        # Mark all as fallback (API error affected entire batch)
        batch_fallback.non_tensor_batch['is_fallback_action'] = np.ones(batch_size, dtype=bool)
        logger.warning(f"Emergency fallback: all {batch_size} envs marked as inactive due to API error")
        
        return batch_fallback, next_obs, rewards, dones, infos

    def vanilla_multi_turn_loop(
            self,
            gen_batch: DataProto,
            actor_rollout_wg,
            envs: EnvironmentManagerBase,
            global_step: int = 0,
            is_train: bool = True,
            ) -> tuple:
        """
        Collects trajectories through parallel agent-environment interaction.
        
        Retry logic is handled at the step level in _execute_step_with_retry:
        - Each generation step retries up to max_rollout_retry_attempts times
        - On failure after max retries, reuses previous action (if available)
        - For first step with no previous action, raises exception
        
        Logs trajectories to wandb immediately after collection.
        
        Parameters:
            gen_batch (DataProto): Initial batch with prompts to start the interaction
            actor_rollout_wg (WorkerGroup): Worker group containing the actor model for policy decisions
            envs (EnvironmentManagerBase): Environment manager containing parallel environment instances
            global_step (int): Current global training step for trajectory logging
            is_train (bool): Whether in training mode (uses max_steps) or validation mode (uses val_max_steps)
        
        Returns:
            tuple: (total_batch_list, episode_rewards, episode_lengths, success, traj_uid)
        """
        batch_size = len(gen_batch.batch)

        # Initial observations from the environment
        obs, infos = envs.reset(kwargs=gen_batch.non_tensor_batch.pop('env_kwargs', None))

        lenght_obs = len(obs['text'])
        assert len(gen_batch.batch) == lenght_obs, f"gen_batch size {len(gen_batch.batch)} does not match obs size {lenght_obs}"
        if self.config.env.rollout.n > 0: # env grouping
            uid_batch = []
            for i in range(batch_size):
                if i % self.config.env.rollout.n == 0:
                    uid = str(uuid.uuid4())
                uid_batch.append(uid)
            uid_batch = np.array(uid_batch, dtype=object)
        else: # no env grouping, set all to the same uid
            uid = str(uuid.uuid4())
            uid_batch = np.array([uid for _ in range(len(gen_batch.batch))], dtype=object)
        is_done = np.zeros(batch_size, dtype=bool)
        traj_uid = np.array([str(uuid.uuid4()) for _ in range(batch_size)], dtype=object)
        total_batch_list = [[] for _ in range(batch_size)]
        total_infos = [[] for _ in range(batch_size)]
        episode_lengths = np.zeros(batch_size, dtype=np.float32)
        episode_rewards = np.zeros(batch_size, dtype=np.float32)
        tool_callings = np.zeros(batch_size, dtype=np.float32)
        previous_text_action = None
        if hasattr(self.config.algorithm, 'max_rollout_retry_attempts'):
            max_retry_attempts = self.config.algorithm.max_rollout_retry_attempts
        else:
            max_retry_attempts = 1
        
        # Determine max steps based on training or validation mode
        # In persistence mode, use max_steps_per_training for training
        if is_train:
            if self.config.env.get('enable_persistence', False):
                max_steps = self.config.env.max_steps_per_training
            else:
                max_steps = self.config.env.max_steps
        else:
            max_steps = self.config.env.val_max_steps
        
        # Trajectory collection loop
        for _step in range(max_steps):
            active_masks = np.logical_not(is_done)

            batch = self.preprocess_batch(gen_batch=gen_batch, obs=obs)

            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
            if "multi_modal_data" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("multi_modal_data")
            if "raw_prompt" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("raw_prompt")
            if "tools_kwargs" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("tools_kwargs")
            batch_input = batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
            )

            batch_input.meta_info = gen_batch.meta_info

            # pad to be divisible by dp_size
            batch_input_padded, pad_size = pad_dataproto_to_divisor(batch_input, actor_rollout_wg.world_size)
            
            # Execute step with retry (generation + projection + env.step)
            batch, next_obs, rewards, dones, infos = self._execute_step_with_retry(
                batch_input_padded=batch_input_padded,
                actor_rollout_wg=actor_rollout_wg,
                pad_size=pad_size,
                batch=batch,
                batch_input=batch_input,
                uid_batch=uid_batch,
                traj_uid=traj_uid,
                envs=envs,
                gen_batch=gen_batch,
                obs=obs,
                previous_text_action=previous_text_action,
                max_attempts=max_retry_attempts,
            )
            
            # With per-environment fallback, previous_text_action is no longer needed
            # Each env's invalid actions are handled individually by the projection function
            # Keep model-generated text actions for reference (not used for fallback anymore)
            text_actions = self.tokenizer.batch_decode(batch.batch['responses'], skip_special_tokens=True)
            previous_text_action = text_actions  # Kept for backward compatibility, unused in per-env fallback
            
            # Record actions for replay (only if ActionRecorder is enabled)
            if self.action_recorder is not None:
                executed_actions = batch.non_tensor_batch.get('executed_actions')
                if executed_actions is not None:
                    for env_idx in range(batch_size):
                        self.action_recorder.record(env_idx, executed_actions[env_idx])

            
            if len(rewards.shape) == 2:
                rewards = rewards.squeeze(1)
            if len(dones.shape) == 2:
                # dones is numpy, delete a dimension
                dones = dones.squeeze(1)

            if 'is_action_valid' in infos[0]:
                batch.non_tensor_batch['is_action_valid'] = np.array([info['is_action_valid'] for info in infos], dtype=bool)
            else:
                batch.non_tensor_batch['is_action_valid'] = np.ones(batch_size, dtype=bool)

            if 'tool_calling' in infos[0]:
                tool_callings[active_masks] += np.array([info['tool_calling'] for info in infos], dtype=np.float32)[active_masks]

            # Handle fallback steps: Keep them ACTIVE for training so the model learns from format errors
            # The invalid_action_penalty in ray_trainer.py will apply a penalty based on is_action_valid
            # This teaches the model that invalid format = negative reward
            # 
            # NOTE: We do NOT exclude fallback steps from training anymore because:
            # - Excluding them means the model never learns from format errors
            # - The model would keep generating invalid output forever
            # - By keeping them active with is_action_valid=False, the penalty is applied
            is_fallback = batch.non_tensor_batch.get('is_fallback_action', np.zeros(batch_size, dtype=bool))
            num_fallback = np.sum(is_fallback)
            if num_fallback > 0:
                # Log but DON'T exclude from training - let invalid_action_penalty handle it
                logger.info(f"Per-env fallback: {num_fallback}/{batch_size} envs used fallback (will receive penalty)")

            # Update episode statistics for active environments (excluding fallback)
            episode_rewards[active_masks] += torch_to_numpy(rewards)[active_masks]
            episode_lengths[active_masks] += 1

            assert len(rewards) == batch_size, f"env should return rewards for all environments, got {len(rewards)} rewards for {batch_size} environments"
            batch.non_tensor_batch['rewards'] = torch_to_numpy(rewards, is_object=True)
            batch.non_tensor_batch['active_masks'] = torch_to_numpy(active_masks, is_object=True)
            
            # Update episode lengths for active environments
            batch_list: list[dict] = to_list_of_dict(batch)

            for i in range(batch_size):
                total_batch_list[i].append(batch_list[i])
                total_infos[i].append(infos[i])

            # Update done states
            is_done = np.logical_or(is_done, dones)
                
            # Update observations for next step
            obs = next_obs

            # Break if all environments are done
            if is_done.all():
                break
        
        # Compute and log state diversity across all environments
        # This measures how many unique final game states exist across n environments
        # Supports ARC-AGI (grid-based) and ALFWorld (action-history-based and observation-based)
        if hasattr(envs, 'get_state_representations'):
            # ALFWorld: log both action-history-based and observation-based diversity
            k_action, freq_action = self._compute_state_diversity(envs, mode="action_history")
            self._log_state_diversity_to_wandb(k_action, freq_action, global_step, suffix="_by_action")
            
            k_obs, freq_obs = self._compute_state_diversity(envs, mode="observation")
            self._log_state_diversity_to_wandb(k_obs, freq_obs, global_step, suffix="_by_obs")
        elif hasattr(envs, 'current_obs'):
            # ARC-AGI: grid-based diversity only
            k, frequency_dict = self._compute_state_diversity(envs)
            self._log_state_diversity_to_wandb(k, frequency_dict, global_step)
        
        success: Dict[str, np.ndarray] = envs.success_evaluator(
                    total_infos=total_infos,
                    total_batch_list=total_batch_list,
                    episode_rewards=episode_rewards, 
                    episode_lengths=episode_lengths,
                    )
        
        # Compute no_change_ratio metric (aggregate across all envs)
        total_no_change_frames = 0
        total_frames = 0
        for env_idx in range(batch_size):
            for step_info in total_infos[env_idx]:
                if 'no_change_detected' in step_info:
                    total_frames += 1
                    if step_info['no_change_detected']:
                        total_no_change_frames += 1
        
        # Compute global ratio
        no_change_ratio = total_no_change_frames / total_frames if total_frames > 0 else 0.0
        
        # Add to success dict as a scalar (not per-env array)
        success['no_change_ratio'] = no_change_ratio
        success['no_change_frames_total'] = total_no_change_frames
        success['total_frames'] = total_frames
        
        # Update synchronizer with final scores if enabled (ARC only)
        # ALFWorld synchronizer uses observation-based sync, not score-based
        if hasattr(envs, 'synchronizer') and envs.synchronizer is not None:
            from agent_system.environments.synchronizer import ARCSynchronizer
            if isinstance(envs.synchronizer, ARCSynchronizer):
                for env_idx in range(batch_size):
                    if len(total_infos[env_idx]) > 0:
                        final_info = total_infos[env_idx][-1]
                        envs.synchronizer.update_score(
                            env_id=env_idx,
                            score=final_info['score'],
                            state=final_info['state']
                        )
        
        # WANDB LOGGING POINT: Always log trajectories immediately after collection
        # - Vanilla mode (filter_groups.enable=False): Logs once per training step
        # - Dynamic mode (filter_groups.enable=True): Logs after each batch collection
        #   May result in multiple logs per training step if loop runs multiple iterations
        self._log_trajectories_to_wandb(
            total_batch_list=total_batch_list,
            total_infos=total_infos,
            episode_rewards=episode_rewards,
            episode_lengths=episode_lengths,
            success=success,
            traj_uid=traj_uid,
            global_step=global_step
        )
        return total_batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings
    
    def dynamic_multi_turn_loop(
            self,
            gen_batch: DataProto, 
            actor_rollout_wg, 
            envs: EnvironmentManagerBase,
            global_step: int = 0,
            ) -> DataProto:
        """
        Conduct dynamic rollouts until a target batch size is met. 
        Keeps sampling until the desired number of effective trajectories is collected.
        Adopted from DAPO (https://arxiv.org/abs/2503.14476)
        
        NOTE: filter_group_data is currently DISABLED. Without filtering:
        - All generated trajectories are kept (no reward variance filtering)
        - First batch typically meets target_size, so loop runs once
        - Logging behavior: Each batch logs immediately after collection
          Multiple logs per training step if loop runs multiple iterations

        Args:
            gen_batch (DataProto): Initial batch for rollout.
            actor_rollout_wg: Actor model workers for generating responses.
            envs (EnvironmentManagerBase): Environment manager instance.
            global_step (int): Current global training step for trajectory logging.

        Returns:
            tuple: (total_batch_list, total_episode_rewards, total_episode_lengths, total_success, total_traj_uid)
                - total_batch_list (List[List[Dict]]): Nested structure - list of trajectories, each containing steps
                - total_episode_rewards (np.ndarray): Rewards per trajectory
                - total_episode_lengths (np.ndarray): Lengths per trajectory
                - total_success (Dict[str, np.ndarray]): Success metrics per trajectory
                - total_traj_uid (np.ndarray): Trajectory IDs
        """
        total_batch_list = []
        total_episode_rewards = []
        total_episode_lengths = []
        total_success = []
        total_traj_uid = []
        total_tool_callings = []
        try_count: int = 0
        max_try_count = self.config.algorithm.filter_groups.max_num_gen_batches
        target_size = self.config.data.train_batch_size * self.config.env.rollout.n

        while len(total_batch_list) < target_size and try_count < max_try_count:

            try_count += 1
            
            # Note: vanilla_multi_turn_loop now handles retry logic internally based on max_rollout_retry_attempts
            logger.info(f"Calling vanilla_multi_turn_loop (try_count={try_count})")
            
            # NOTE: Immediate logging enabled after each batch collection
            # - Each batch will be logged separately to wandb
            # - If loop runs multiple times, there will be multiple logs per training step
            # - No consolidated logging at the end
            batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings = self.vanilla_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
                global_step=global_step,
                is_train=True,  # dynamic_multi_turn_loop is only called during training
            )
            
            # Check if rollout returned empty (failed after all retries)
            if len(batch_list) == 0:
                logger.warning(f"vanilla_multi_turn_loop returned empty batch, continuing to next batch")
                continue
            
            logger.info(f"vanilla_multi_turn_loop succeeded on try_count={try_count}")
            
            # TEMPORARILY DISABLED: filter_group_data for debugging/testing
            # batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings = filter_group_data(
            #     batch_list=batch_list, 
            #     episode_rewards=episode_rewards, 
            #     episode_lengths=episode_lengths, 
            #     success=success, 
            #     traj_uid=traj_uid, 
            #     tool_callings=tool_callings,
            #     config=self.config,
            #     last_try=(try_count == max_try_count),
            # )
            # Note: Without filtering, all generated trajectories will be kept (no reward variance filtering)
            
            # Keep nested structure: batch_list remains List[List[Dict]]
            # We accumulate trajectories (NOT flattened) to maintain structure for gather_rollout_data
            total_batch_list.extend(batch_list)  # Extend with list of trajectories
            total_episode_rewards.append(episode_rewards)
            total_episode_lengths.append(episode_lengths)
            total_success.append(success)
            total_traj_uid.append(traj_uid)
            total_tool_callings.append(tool_callings)
        
        if len(total_batch_list) == 0:
            logger.warning("No successful rollouts in dynamic sampling, returning empty DataProto")
            return [], np.array([]), np.array([]), {}, np.array([]), np.array([])
        
        total_episode_rewards = np.concatenate(total_episode_rewards, axis=0)
        total_episode_lengths = np.concatenate(total_episode_lengths, axis=0)
        total_tool_callings = np.concatenate(total_tool_callings, axis=0)
        
        # Aggregate success metrics - handle both per-trajectory arrays and scalar metrics
        total_success_dict = {}
        scalar_keys = {'no_change_ratio', 'no_change_frames_total', 'total_frames'}
        
        for key in total_success[0].keys():
            if key in scalar_keys:
                # For scalar metrics, aggregate across batches
                if key == 'no_change_ratio':
                    # Recompute ratio from aggregated counts
                    total_no_change = sum(success.get('no_change_frames_total', 0) for success in total_success)
                    total_all_frames = sum(success.get('total_frames', 0) for success in total_success)
                    total_success_dict[key] = total_no_change / total_all_frames if total_all_frames > 0 else 0.0
                else:
                    # Sum the counts
                    total_success_dict[key] = sum(success[key] for success in total_success)
            else:
                # For per-trajectory arrays, concatenate
                total_success_dict[key] = np.concatenate([success[key] for success in total_success], axis=0)
        
        total_success = total_success_dict
        total_traj_uid = np.concatenate(total_traj_uid, axis=0)

        # WANDB LOGGING REMOVED: Logging now happens immediately after each batch collection
        # Each call to vanilla_multi_turn_loop logs its own data (log_to_wandb=True)
        # This means multiple logs per training step if loop runs multiple iterations

        return total_batch_list, total_episode_rewards, total_episode_lengths, total_success, total_traj_uid, total_tool_callings

    def multi_turn_loop(
            self,
            gen_batch: DataProto, 
            actor_rollout_wg, 
            envs: EnvironmentManagerBase,
            is_train: bool = True,
            global_step: int = 0,
            ) -> DataProto:
        """
        Select and run the appropriate rollout loop (dynamic or vanilla).

        Args:
            gen_batch (DataProto): Initial prompt batch.
            actor_rollout_wg: Actor model workers.
            envs (EnvironmentManagerBase): Environment manager for interaction.
            is_train (bool): Whether in training mode (affects dynamic sampling).
            global_step (int): Current global training step for logging.

        Returns:
            DataProto: Final collected trajectory data with metadata.
            
        Usage from trainer:
            # Pass global_step from trainer to enable trajectory logging
            gen_batch_output = self.traj_collector.multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=self.actor_rollout_wg,
                envs=self.envs,
                is_train=True,
                global_step=self.global_steps  # Pass trainer's global step counter
            )
        """
        if is_train:
            gen_batch = gen_batch.repeat(repeat_times=self.config.env.rollout.n, interleave=True)
         
        # Initial observations from the environment
        if self.config.algorithm.filter_groups.enable and is_train:
            # Dynamic Sampling (for DAPO and Dynamic GiGPO)
            total_batch_list, total_episode_rewards, total_episode_lengths, total_success, total_traj_uid, total_tool_callings = \
                self.dynamic_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
                global_step=global_step,
            )
        else:
            # Vanilla Sampling (retry logic is inside vanilla_multi_turn_loop)
            total_batch_list, total_episode_rewards, total_episode_lengths, total_success, total_traj_uid, total_tool_callings = \
                self.vanilla_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
                global_step=global_step,
                is_train=is_train,
            )
        if len(total_batch_list) == 0:
            logger.warning("No successful rollouts collected, returning None")
            return None
        
        assert len(total_batch_list) == len(total_episode_rewards)
        assert len(total_batch_list) == len(total_episode_lengths)
        assert len(total_batch_list) == len(total_traj_uid)
        assert len(total_batch_list) == len(total_tool_callings)
        

        # Create trajectory data
        gen_batch_output: DataProto = self.gather_rollout_data(
            total_batch_list=total_batch_list,
            episode_rewards=total_episode_rewards,
            episode_lengths=total_episode_lengths,
            success=total_success,
            traj_uid=total_traj_uid,
            tool_callings=total_tool_callings,
        )
        return gen_batch_output