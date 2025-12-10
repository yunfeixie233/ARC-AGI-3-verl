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

from typing import List, Tuple, Dict, Any, Optional
import numpy as np
import re
import logging
from agent_system.environments.base import EnvironmentManagerBase, to_numpy
from agent_system.memory import SimpleMemory
from agent_system.utils import FrameProcessor

logger = logging.getLogger(__name__)


class ARCEnvironmentManager(EnvironmentManagerBase):
    """
    Environment manager for ARC-AGI-3.
    Handles the ARC-AGI environment with initial RESET action and multimodal observations.
    """
    
    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)
        self.initial_reset_done = False
        self.frame_processor = FrameProcessor()
        self.current_states = []
        self.text_only_mode = bool(getattr(self.config.env, 'arc_text_only', False))
        
        # Determine memory store mode once at initialization

        self.memory_store_mode = self.config.env.memory_store_mode

        
        # Validate mode
        if self.memory_store_mode not in ['response', 'component']:
            raise ValueError(
                f"Unknown memory_store_mode: '{self.memory_store_mode}'. "
                f"Supported modes: ['response', 'component']"
            )
        
        # Single variable for previous observations (stores only what's needed based on mode)
        # Bridges the gap between successive step() calls for (observation, action) pairing
        self.pre_obs = []  # Observations from previous step (format depends on memory_store_mode)
        
        # Persistence support
        self.persistence_enabled = self.config.env.get('enable_persistence', False)
        self.first_reset_done = False
        
        # Synchronization support
        self.synchronizer = None
        self.previous_info_list = []
        self.current_training_step = 0
        
        # Playback FPS for action replay (mimics agent.py Playback class)
        # Default 25 FPS: safe for 2000 req/min API limit (25*60=1500 < 2000)
        self.playback_fps = self.config.env.get('playback_fps', 25)
    
    def reset(self, kwargs):
        """Reset and handle initial RESET action for ARC-AGI.
        
        With persistence enabled, subsequent resets skip environment reset and preserve memory.
        """
        # Determine if we should skip reset (persistence mode after first reset)
        skip_reset = self.persistence_enabled and self.first_reset_done
        
        # Call environment reset with skip flag
        obs_list, info_list = self.envs.reset(skip_reset=skip_reset)
        
        # Only reset memory if NOT persisting
        if not skip_reset:
            self.memory.reset(batch_size=len(obs_list))
        
        # Handle initial RESET action only on first reset
        # NOTE: This RESET action MUST be recorded to the synchronizer for uniform handling.
        # All RESETs (initial or during gameplay) go through the action system.
        # During synchronization, replaying the action sequence will include this initial RESET.
        if not self.initial_reset_done:
            reset_actions = [0] * len(obs_list)
            reset_action_data = [None] * len(obs_list)
            
            # Calculate step_idx BEFORE recording (should be 0 for initial RESET)
            step_indices = [0] * len(obs_list)
            
            # Get scores before RESET (should be 0 for initial state)
            scores_before = [0] * len(obs_list)
            
            # Send RESET action to API
            # ARCEnv.reset() only opened scorecard, didn't send RESET to API yet
            obs_list, _, _, info_list = self.envs.step(reset_actions, reset_action_data)
            
            # CRITICAL: Record initial RESET to synchronizer for uniform handling
            # We call self.envs.step() directly (bypassing ARCEnvironmentManager.step()),
            # so we must manually record to synchronizer here
            if self.synchronizer is not None:
                for i in range(len(obs_list)):
                    self.synchronizer.record_action(
                        env_id=i,
                        text_action="RESET",  # Text representation of RESET action
                        action_id=0,           # Action ID for RESET
                        action_data=None,      # No additional data for RESET
                        score_before=scores_before[i],
                        score_after=info_list[i]['score'],
                        state_after=info_list[i]['state'],
                        training_step=self.current_training_step,
                        step_idx=step_indices[i]
                    )
            
            self.initial_reset_done = True
        
        # Format observations: init=True only on actual reset, init=False when persisting (to include history)
        observations = self._format_observations(obs_list, info_list, init=(not skip_reset))
        
        self.current_obs = obs_list
        
        # CRITICAL: Store initial observations to pair with first action
        # Memory pattern: each entry is (observation_that_led_to_action, action_taken)
        # Without storing initial obs here, the first step() call would have nothing to pair with first action
        # Compute ONLY what's needed based on memory_store_mode (determined at init)
        # Only update pre_obs if NOT skipping reset (on skip, pre_obs already contains last step's observation)
        if not skip_reset:
            if self.memory_store_mode == 'response':
                self.pre_obs = self._build_text_only_obs(obs_list, info_list)
            elif self.memory_store_mode == 'component':
                self.pre_obs = self._extract_component_contexts(obs_list)
            else:
                raise ValueError(
                    f"Unknown memory_store_mode: '{self.memory_store_mode}'. "
                    f"Supported modes: ['response', 'component']"
                )
        
        self.current_states = [info['state'] for info in info_list]
        
        # Track info for synchronizer (need previous info for score_before tracking)
        self.previous_info_list = info_list
        
        # Mark that first reset is complete
        self.first_reset_done = True
        
        return observations, info_list
    
    def step(self, text_actions: List[str]):
        """Execute text actions in the environment.
        
        Mimics random_agent logic: checks if state is NOT_PLAYED or GAME_OVER,
        and if so, sends RESET action instead of using LLM-generated action.
        
        Per-environment fallback: If an action has invalid format (e.g., missing <think> block),
        the projection function returns a fallback action for that specific environment.
        The validity info is passed through to infos for tracking.
        """
        # Projection now returns 4 values: actions, valids, action_data_list, error_messages
        # It does NOT raise errors - instead returns fallback actions with valid=False
        actions, valids, action_data_list, error_messages = self.projection_f(text_actions)
        executed_text_actions = list(text_actions)
        
        # Get scores before stepping (for synchronizer)
        scores_before = [info['score'] for info in self.previous_info_list] if self.previous_info_list else [0] * len(text_actions)
        
        for i in range(len(actions)):
            if self.current_states[i] in ['NOT_PLAYED', 'GAME_OVER']:
                actions[i] = 0
                action_data_list[i] = None
                valids[i] = True
                error_messages[i] = ""  # RESET is valid, clear any projection error
                executed_text_actions[i] = "RESET"
        
        # Calculate step_idx BEFORE storing to memory (index of current step being recorded)
        step_indices = [len(self.memory[i]) if self.memory._data else 0 for i in range(len(text_actions))]
        
        next_obs_list, reward_list, done_list, info_list = self.envs.step(actions, action_data_list)
        
        # Store memory: pair (previous_observation, action_just_taken, validity_message)
        # self.pre_obs was set in reset() or previous step()
        # It contains the observation from BEFORE this action was taken
        # text_actions contains the action that was just executed
        # Compare previous and current observations to mark action validity
        self._store_memory_based_on_mode(executed_text_actions, self.pre_obs, self.current_obs, next_obs_list)
        
        # Record actions to synchronizer if enabled
        if self.synchronizer is not None:
            for i in range(len(text_actions)):
                self.synchronizer.record_action(
                    env_id=i,
                    text_action=executed_text_actions[i],
                    action_id=actions[i],
                    action_data=action_data_list[i],
                    score_before=scores_before[i],
                    score_after=info_list[i]['score'],
                    state_after=info_list[i]['state'],
                    training_step=self.current_training_step,
                    step_idx=step_indices[i]
                )
        
        for i, info in enumerate(info_list):
            info['is_action_valid'] = valids[i]
            info['executed_action'] = executed_text_actions[i]
            info['projection_error'] = error_messages[i] if error_messages[i] else None
            info['used_fallback_action'] = not valids[i]  # True if projection failed and fallback was used
        
        # Clear history for environments that passed a level (score increased)
        # Previous history is no longer relevant after passing a level
        for i in range(len(info_list)):
            score_before = scores_before[i]
            score_after = info_list[i]['score']
            if score_after > score_before:
                memory_len_before = len(self.memory[i])
                self.memory.clear_single_env(i)
                logger.warning(
                    f"[MEMORY_CLEAR] Env {i} passed level: score {score_before} -> {score_after}, "
                    f"cleared {memory_len_before} history entries, state={info_list[i]['state']}"
                )
        
        next_observations = self._format_observations(next_obs_list, info_list)
        
        self.current_obs = next_obs_list
        
        # CRITICAL: Update pre_obs for the NEXT step() call
        # The next step() will store (current_obs, next_action)
        # So we save current observation now to pair with next action later
        # Flow: reset()->pre_obs1 | step1()->store(pre_obs1,act1)->pre_obs2 | step2()->store(pre_obs2,act2)
        # Compute ONLY what's needed based on memory_store_mode
        if self.memory_store_mode == 'response':
            self.pre_obs = self._build_text_only_obs(next_obs_list, info_list)
        elif self.memory_store_mode == 'component':  # component mode
            self.pre_obs = self._extract_component_contexts(next_obs_list)
        else:
            raise ValueError(
                f"Unknown memory_store_mode: '{self.memory_store_mode}'. "
                f"Supported modes: ['response', 'component']"
            )
        self.current_states = [info['state'] for info in info_list]
        
        # Update previous_info_list for next step
        self.previous_info_list = info_list
        
        rewards = to_numpy(reward_list)
        dones = to_numpy(done_list)
        
        return next_observations, rewards, dones, info_list
    
    def _format_observations(self, obs_list, info_list, init=False):
        """Format observations into the expected structure."""
        text_obs = self.build_text_obs(obs_list, info_list, init)
        
        image_obs = []
        anchor_obs = []
        for obs in obs_list:
            image_entry, grid_entry = self._extract_image_and_grid(obs)
            if self.text_only_mode:
                image_obs.append(None)
            else:
                image_obs.append(image_entry)
            anchor_obs.append(self._extract_anchor_from_grid(grid_entry))
        
        if self.text_only_mode:
            image_obs = np.array(image_obs, dtype=object)
        else:
            image_obs = np.array(image_obs)
        # Use object array for anchor_obs to handle variable grid shapes in ARC-AGI
        anchor_obs = np.array(anchor_obs, dtype=object) 
        
        return {
            'text': text_obs,
            'image': image_obs,
            'anchor': anchor_obs
        }
    
    def build_text_obs(self, obs_list: List[Any], info_list: List[Dict], init: bool = False) -> List[str]:
        """Build text observations using ARC-AGI prompts with component context."""
        from agent_system.environments.prompts.arc_agi import get_arc_template
        
        text_obs = []
        
        # Fetch history if not initial step and history_length > 0 (following Sokoban pattern)
        if not init and self.config.env.history_length > 0:
            # Use obs_key based on memory_store_mode (determined at initialization)
            obs_key = self._get_obs_key_for_mode()
            
            # Get history format from config (default: v0)
            history_format = self.config.env.get('history_format', 'v0')
            
            # Get history type from config (default: 'all')
            # 'all': include latest N entries (original behavior)
            # 'valid': only include entries where action caused frame change
            history_type = self.config.env.get('history_type', 'all')
            
            if history_type == 'valid':
                # Filter to only include entries where frame changed
                memory_contexts, valid_lens = self._fetch_valid_history(
                    history_length=self.config.env.history_length,
                    history_format=history_format,
                    obs_key=obs_key,
                    action_key="action",
                    response_key="response"
                )
            else:
                # Default: include latest N entries
                memory_contexts, valid_lens = self.memory.fetch(
                    self.config.env.history_length,
                    obs_key=obs_key,
                    action_key="action",
                    history_format=history_format,
                    response_key="response"
                )
        
        for i, (obs, info) in enumerate(zip(obs_list, info_list)):
            if isinstance(obs, dict) and 'grid' in obs:
                grid = obs['grid']
            else:
                grid = obs
            
            grid_text = self._grid_to_text(grid)
            
            grid_array = self._grid_to_array(grid)
            _, components = self.frame_processor.segment_frame(grid_array)
            assert len(components) > 0, f"No components found for grid {grid_text}"
            component_context = self.frame_processor.build_component_context(components)
            
            score = info['score']
            
            if hasattr(self.config.env, 'arc_prompt_template'):
                template_name = self.config.env.arc_prompt_template
            else:
                template_name = 'ARC_AGI_BASIC_TEMPLATE'
            
            # Check if this is a BOARD template (uses text-based grid instead of image)
            is_board_template = 'BOARD' in template_name or template_name == 'basic_board'
            
            # Build prompt with or without history (following Sokoban pattern)
            if init or self.config.env.history_length <= 0:
                # No history - initial step or history disabled
                template = get_arc_template(template_name, with_history=False)
                if is_board_template:
                    prompt = template.format(
                        component_context=component_context,
                        score=score,
                        grid_text=grid_text
                    )
                else:
                    prompt = template.format(
                        component_context=component_context,
                        score=score
                    )
            else:
                # Include history
                template = get_arc_template(template_name, with_history=True)
                step_count = len(self.memory[i])
                current_step = step_count + 1
                
                # Format the prompt with history information
                if is_board_template:
                    prompt = template.format(
                        component_context=component_context,
                        score=score,
                        step_count=step_count,
                        history_length=valid_lens[i],
                        action_history=memory_contexts[i],
                        current_step=current_step,
                        grid_text=grid_text
                    )
                else:
                    prompt = template.format(
                        component_context=component_context,
                        score=score,
                        step_count=step_count,
                        history_length=valid_lens[i],
                        action_history=memory_contexts[i],
                        current_step=current_step
                    )
            
            text_obs.append(prompt)
        
        return text_obs
    
    def _build_text_only_obs(self, obs_list: List[Any], info_list: List[Dict]) -> List[str]:
        """
        Build text-only observations for history storage (no <image> tags).
        This provides a summary of the observation that can be included in history.
        """
        text_only_obs = []
        
        for obs, info in zip(obs_list, info_list):
            if isinstance(obs, dict) and 'grid' in obs:
                grid = obs['grid']
            else:
                grid = obs
            
            # Get basic info about the observation
            grid_array = self._grid_to_array(grid)
            _, components = self.frame_processor.segment_frame(grid_array)
            
            score = info['score']
            state = info['state']
            
            # Create a concise text description without <image> tags
            summary = f"Score: {score}, State: {state}, Components: {len(components)} interactive objects detected"
            text_only_obs.append(summary)
        
        return text_only_obs
    
    def _grid_to_array(self, grid):
        """Convert grid to numpy array for frame processing."""
        if isinstance(grid, np.ndarray):
            grid_array = grid
        else:
            grid_array = np.array(grid)
        
        if len(grid_array.shape) == 3:
            grid_array = grid_array[0]
        
        return grid_array
    
    def _grid_to_text(self, grid):
        """Convert grid to raw list[list[int]] text representation with shape info."""
        if isinstance(grid, np.ndarray):
            grid = grid.tolist()
        
        if grid and len(grid) > 0 and isinstance(grid[0][0], list):
            grid = grid[0]
        
        # Get shape
        num_rows = len(grid)
        num_cols = len(grid[0]) if num_rows > 0 else 0
        
        # Build raw list representation
        text_lines = []
        text_lines.append(f"Shape: {num_rows} rows x {num_cols} columns")
        text_lines.append(f"Format: list[list[int]] where grid[row][col] gives the cell value at (row, col)")
        text_lines.append(f"Cell values 0-15 represent different colors")
        text_lines.append("")
        text_lines.append(repr(grid))
        
        return "\n".join(text_lines)
    
    def _extract_component_contexts(self, obs_list: List[Any]) -> List[str]:
        """Extract component contexts from observations.
        
        Args:
            obs_list: List of observations from the environment
            
        Returns:
            List of component context strings for each environment
        """
        component_contexts = []
        for obs in obs_list:
            if isinstance(obs, dict) and 'grid' in obs:
                grid = obs['grid']
            else:
                grid = obs
            
            grid_array = self._grid_to_array(grid)
            _, components = self.frame_processor.segment_frame(grid_array)
            component_context = self.frame_processor.build_component_context(components)
            component_contexts.append(component_context)
        
        return component_contexts
    
    def _extract_image_and_grid(self, obs_entry):
        """Return image and grid components from environment observation."""
        if isinstance(obs_entry, dict):
            return obs_entry.get('image'), obs_entry.get('grid')
        return None, obs_entry

    def _extract_anchor_from_grid(self, grid):
        """Derive anchor representation from grid data."""
        if grid is None:
            return None
        grid_array = self._grid_to_array(grid)
        if grid_array.ndim == 0:
            return grid_array
        return grid_array[-1]
    
    def _store_memory_based_on_mode(
        self, 
        text_actions: List[str], 
        pre_obs: List[str],
        pre_obs_list: List[Any],
        current_obs_list: List[Any],
        env_id: int = None
    ):
        """Store memory data based on configured memory_store_mode.
        
        Compares observations before and after actions to determine if the action
        caused a valid state change (grid changed) or not (grid unchanged).
        
        Args:
            text_actions: List of text actions taken by the agent (full model response)
            pre_obs: Observations from BEFORE the actions were taken
                    (format depends on self.memory_store_mode set at initialization)
            pre_obs_list: Full observation list from BEFORE actions (contains grids)
            current_obs_list: Full observation list AFTER actions (contains grids)
            env_id: If specified, store only for this environment (single-env mode for sync)
        """
        obs_key = self._get_obs_key_for_mode()
        
        # Parse text actions to extract only coordinates from <answer> tags
        parsed_actions = self._parse_actions(text_actions)
        
        # Compare observations to build validity messages (use parsed actions)
        validity_messages = self._build_validity_messages(pre_obs_list, current_obs_list, parsed_actions)
        
        if env_id is not None:
            self.memory.store_single(env_id, {
                obs_key: pre_obs[0],
                'action': parsed_actions[0],
                'response': text_actions[0],
                'validity': validity_messages[0]
            })
        else:
            self.memory.store({
                obs_key: pre_obs,
                'action': parsed_actions,
                'response': text_actions,
                'validity': validity_messages
            })
    
    def _parse_actions(self, text_actions: List[str]) -> List[str]:
        """Parse text actions to extract only coordinates from <answer> tags.
        
        Args:
            text_actions: List of raw text actions (e.g., "<answer>(10, 20)</answer>")
            
        Returns:
            List of parsed actions containing only coordinates (e.g., "(10, 20)")
        """
        parsed_actions = []
        
        for action in text_actions:
            # Extract content between <answer> and </answer> tags
            match = re.search(r'<answer>(.*?)</answer>', action, re.DOTALL)
            if match:
                # Extract the coordinate part
                parsed_action = match.group(1).strip()
            else:
                # Fallback: if no <answer> tags found, use the original action
                parsed_action = action.strip()
            
            parsed_actions.append(parsed_action)
        
        return parsed_actions
    
    def _build_validity_messages(
        self, 
        pre_obs_list: List[Any], 
        current_obs_list: List[Any],
        text_actions: List[str]
    ) -> List[str]:
        """Build validity messages by comparing observations before and after actions.
        
        Args:
            pre_obs_list: Observations from BEFORE actions
            current_obs_list: Observations AFTER actions
            text_actions: Text actions that were taken
            
        Returns:
            List of validity message strings for each environment
        """
        validity_messages = []
        
        for i, (pre_obs, current_obs, action) in enumerate(zip(pre_obs_list, current_obs_list, text_actions)):
            # Extract grids from observations
            pre_grid = self._extract_grid_from_obs(pre_obs)
            current_grid = self._extract_grid_from_obs(current_obs)
            
            # Compare grids to determine if action was effective
            grids_identical = self._are_grids_identical(pre_grid, current_grid)
            
            if grids_identical:
                validity_msg = f"Action had no effect - the grid state remained unchanged after executing: {action}"
            else:
                validity_msg = f"Action was effective - the grid state changed after executing: {action}"
            
            validity_messages.append(validity_msg)
        
        return validity_messages
    
    def _extract_grid_from_obs(self, obs: Any) -> Any:
        """Extract grid data from observation.
        
        Args:
            obs: Observation (may be dict or direct grid)
            
        Returns:
            Grid data
        """
        if isinstance(obs, dict) and 'grid' in obs:
            grid = obs['grid']
            # Return the latest grid (last element if it's a list)
            if isinstance(grid, list) and len(grid) > 0:
                return grid[-1]
            return grid
        return obs
    
    def _are_grids_identical(self, grid1: Any, grid2: Any) -> bool:
        """Check if two grids are identical.
        
        Similar to are_grids_identical from prompt_configs.py
        
        Args:
            grid1: First grid
            grid2: Second grid
            
        Returns:
            True if grids are identical, False otherwise
        """
        if grid1 is None or grid2 is None:
            return False
        
        # Convert to comparable format
        if hasattr(grid1, 'tolist'):
            grid1_list = grid1.tolist()
        else:
            grid1_list = grid1
            
        if hasattr(grid2, 'tolist'):
            grid2_list = grid2.tolist()
        else:
            grid2_list = grid2
        
        # Deep comparison
        return grid1_list == grid2_list
    
    def _get_obs_key_for_mode(self) -> str:
        """Get the observation key for memory storage/fetch based on mode.
        
        Returns:
            The observation key to use for memory operations
        """
        if self.memory_store_mode == 'response':
            return 'text_obs'
        elif self.memory_store_mode == 'component':
            return 'component_context'
        else:
            raise ValueError(
                f"Unknown memory_store_mode: '{self.memory_store_mode}'. "
                f"Supported modes: ['response', 'component']"
            )
    
    def _fetch_valid_history(
        self,
        history_length: int,
        history_format: str,
        obs_key: str,
        action_key: str = "action",
        response_key: str = "response"
    ) -> Tuple[List[str], List[int]]:
        """
        Fetch history entries where the action caused a frame change (valid actions only).
        
        This is ARC-specific filtering that only includes steps where the grid state
        actually changed after executing the action.
        
        Args:
            history_length: Maximum number of valid entries to retrieve per environment
            history_format: Format mode for history output ('v0', 'v1', 'v2')
            obs_key: Key for observation in stored records
            action_key: Key for action in stored records
            response_key: Key for full model response in stored records
            
        Returns:
            memory_contexts: List of formatted history strings for each environment
            valid_lengths: List of actual number of valid history entries per environment
        """
        memory_contexts = []
        valid_lengths = []
        
        for env_idx in range(self.memory.batch_size):
            all_records = self.memory[env_idx]
            
            # Filter to only records where action was effective (frame changed)
            valid_records = []
            valid_original_indices = []
            for idx, rec in enumerate(all_records):
                validity = rec.get('validity', '')
                if 'Action was effective' in validity:
                    valid_records.append(rec)
                    valid_original_indices.append(idx)
            
            # Take the last history_length valid entries
            recent_valid = valid_records[-history_length:]
            recent_indices = valid_original_indices[-history_length:]
            valid_len = len(recent_valid)
            
            # Format the entries (similar to SimpleMemory.fetch logic)
            lines = []
            for j, rec in enumerate(recent_valid):
                # Use original step number (1-indexed)
                step_num = recent_indices[j] + 1
                
                if history_format == "v0":
                    act = rec[action_key]
                    obs = rec[obs_key]
                    if 'validity' in rec:
                        validity = rec['validity']
                        lines.append(
                            f"[Step {step_num} - Observation: '{obs}', Action: '{act}', Result: '{validity}']"
                        )
                    else:
                        lines.append(
                            f"[Observation {step_num}: '{obs}', Action {step_num}: '{act}']"
                        )
                
                elif history_format == "v1":
                    response = rec[response_key]
                    if 'validity' in rec:
                        validity = rec['validity']
                        lines.append(f"[Step {step_num}] {response}\nResult: '{validity}'")
                    else:
                        lines.append(f"[Step {step_num}] {response}")
                
                elif history_format == "v2":
                    act = rec[action_key]
                    if 'validity' in rec:
                        validity = rec['validity']
                        lines.append(f"[Step {step_num}] Action: {act}, Result: '{validity}'")
                    else:
                        lines.append(f"[Step {step_num}] Action: {act}")
                
                else:
                    raise ValueError(
                        f"Unknown history_format: '{history_format}'. "
                        f"Supported formats: ['v0', 'v1', 'v2']"
                    )
            
            memory_contexts.append("\n".join(lines))
            valid_lengths.append(valid_len)
        
        return memory_contexts, valid_lengths
    
    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        """Process batch results for success metrics."""
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if 'active_masks' in batch_item:
                active = batch_item['active_masks']
            else:
                active = True
            if active:
                info = total_infos[batch_idx][i]
                won_value = float(info.get('won', False))
                success['success_rate'].append(won_value)
                success['final_score_this_traj'].append(info['score'])
                return
    
    def reset_single_env(self, env_id: int) -> Tuple[Any, Dict]:
        """
        Reset a single environment (for synchronization).
        
        Args:
            env_id: Environment index to reset
            
        Returns:
            (obs, info) for the reset environment
        """
        # ARCEnv.reset() only opens the scorecard; the replayed RESET action
        # will start the game and record the first step just like the source run.
        obs, info = self.envs.reset_single_env(env_id)

        self.current_obs[env_id] = obs
        self.current_states[env_id] = info['state']
        self.previous_info_list[env_id] = info

        if self.memory_store_mode == 'response':
            self.pre_obs[env_id] = self._build_text_only_obs([obs], [info])[0]
        elif self.memory_store_mode == 'component':
            self.pre_obs[env_id] = self._extract_component_contexts([obs])[0]
        
        return obs, info
    
    def step_single_env_with_memory(
        self,
        env_id: int,
        text_action: str,
        record_to_synchronizer: bool = True,
        replay_step_idx: Optional[int] = None,
        replay_action_id: Optional[int] = None,
        replay_action_data: Optional[Dict] = None
    ) -> Tuple[Any, float, bool, Dict]:
        """
        Execute action on single environment and record to memory.
        
        This is used during synchronization replay to ensure memory is
        properly recorded just like in normal step().
        
        Args:
            env_id: Environment index
            text_action: Text action to execute
            record_to_synchronizer: If True, record action to synchronizer (default: True)
                                    Set to False during replay to avoid duplicate recording
            replay_step_idx: If provided, use this step_idx instead of calculating from memory length
                             (used during synchronization replay to maintain original indices)
            replay_action_id: If provided, use this action_id directly (skip projection)
                              This ensures deterministic replay using the exact same action
            replay_action_data: If provided, use this action_data directly (skip projection)
                                This ensures deterministic replay using the exact same action data
            
        Returns:
            (obs, reward, done, info)
        """
        # During replay with stored action data, use it directly (skip projection)
        if replay_action_id is not None:
            action = replay_action_id
            action_data = replay_action_data
            valid = True
            error_msg = None
        # Special handling for RESET action (recorded during initial reset)
        elif text_action == "RESET":
            action = 0
            action_data = None
            valid = True
            error_msg = None
        else:
            # Normal action projection for ACTION6 (click coordinates)
            # Projection now returns 4 values and doesn't raise errors
            actions, valids, action_data_list, error_messages = self.projection_f([text_action])
            action = actions[0]
            action_data = action_data_list[0]
            valid = valids[0]
            error_msg = error_messages[0] if error_messages[0] else None
        
        score_before = self.previous_info_list[env_id]['score'] if self.previous_info_list and len(self.previous_info_list) > env_id else 0
        
        # Calculate step_idx BEFORE storing to memory (index of current step being recorded)
        # During replay, use the provided step_idx to maintain consistency
        if replay_step_idx is not None:
            step_idx = replay_step_idx
        else:
            step_idx = len(self.memory[env_id]) if self.memory._data else 0
        
        obs, reward, done, info = self.envs.step_single_env(env_id, action, action_data)
        
        pre_obs_single = [self.pre_obs[env_id]]
        current_obs_single = [self.current_obs[env_id]]
        next_obs_single = [obs]
        text_actions_single = [text_action]
        
        self._store_memory_based_on_mode(
            text_actions_single, pre_obs_single, current_obs_single, next_obs_single,
            env_id=env_id
        )
        
        # Only record to synchronizer if not replaying (to avoid duplicates)
        if self.synchronizer is not None and record_to_synchronizer:
            self.synchronizer.record_action(
                env_id=env_id,
                text_action=text_action,
                action_id=action,
                action_data=action_data,
                score_before=score_before,
                score_after=info['score'],
                state_after=info['state'],
                training_step=self.current_training_step,
                step_idx=step_idx
            )
        
        # Clear history when score increases (passed a level)
        # Only do this when NOT in replay mode (replay_action_id is None)
        # During sync replay, the sync process handles memory separately
        if replay_action_id is None and info['score'] > score_before:
            memory_len_before = len(self.memory[env_id])
            self.memory.clear_single_env(env_id)
            logger.warning(
                f"[MEMORY_CLEAR] Env {env_id} passed level (single_env): score {score_before} -> {info['score']}, "
                f"cleared {memory_len_before} history entries, state={info['state']}"
            )
        
        if self.memory_store_mode == 'response':
            self.pre_obs[env_id] = self._build_text_only_obs([obs], [info])[0]
        elif self.memory_store_mode == 'component':
            self.pre_obs[env_id] = self._extract_component_contexts([obs])[0]
        
        self.current_obs[env_id] = obs
        self.current_states[env_id] = info['state']
        self.previous_info_list[env_id] = info
        
        return obs, reward, done, info
    
    def replay_actions_on_env(
        self,
        env_id: int,
        action_sequence: List
    ) -> Tuple[int, str]:
        """
        Replay a sequence of actions on a specific environment.
        
        Mimics the Playback class from agent.py by implementing rate limiting
        to avoid overwhelming the API.
        
        Args:
            env_id: Environment index
            action_sequence: List of ActionRecord to replay
            
        Returns:
            (final_score, final_state)
        """
        import time
        
        # Get initial state from previous_info_list (set by reset_single_env)
        if self.previous_info_list and len(self.previous_info_list) > env_id:
            final_score = self.previous_info_list[env_id]['score']
            final_state = self.previous_info_list[env_id]['state']
        else:
            final_score = 0
            final_state = "NOT_PLAYED"
        
        # Calculate target frame time based on playback_fps (mimics agent.py Playback class)
        target_frame_time = 1.0 / self.playback_fps
        
        for action_record in action_sequence:
            loop_start_time = time.time()
            
            # Don't record to synchronizer during replay (actions already recorded)
            # Pass the original step_idx, action_id, and action_data to maintain consistency
            # Using stored action_id/action_data ensures deterministic replay without re-projection
            obs, reward, done, info = self.step_single_env_with_memory(
                env_id=env_id,
                text_action=action_record.text_action,
                record_to_synchronizer=False,
                replay_step_idx=action_record.step_idx,
                replay_action_id=action_record.action_id,
                replay_action_data=action_record.action_data
            )
            final_score = info['score']
            final_state = info['state']
            
            # Rate limiting: sleep to maintain playback_fps (mimics agent.py lines 278-282)
            elapsed_time = time.time() - loop_start_time
            sleep_time = max(0, target_frame_time - elapsed_time)
            if sleep_time > 0:
                time.sleep(sleep_time)
        
        return final_score, final_state
    
    def copy_env_state(self, source_env_id: int, target_env_id: int):
        """
        Copy memory from source environment to target environment.
        
        Only copies memory (action history). Does NOT copy observations or other state
        variables because those must match the target's actual API state after replay.
        
        After replay:
        - Target's API state matches source (verified by score/state)
        - Target's observations come from target's API during replay (correct)
        - Target's memory should match source's memory (copied here)
        
        This ensures:
        - Memory is identical (for history context in prompts)
        - Observations match each environment's actual API state (consistency)
        - Scores and states are verified to match (validated during sync)
        
        Args:
            source_env_id: Environment index to copy from
            target_env_id: Environment index to copy to
        """
        # Only copy memory - observations must come from each env's own API
        self.memory.copy_memory(source_env_id, target_env_id)

