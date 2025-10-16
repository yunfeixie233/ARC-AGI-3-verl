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

from typing import List, Tuple, Dict, Any
import numpy as np
from agent_system.environments.base import EnvironmentManagerBase, to_numpy
from agent_system.memory import SimpleMemory
from agent_system.utils import FrameProcessor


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
        self.pre_text_obs = []  # Store text observations for history (like Sokoban)
    
    def reset(self, kwargs):
        """Reset and handle initial RESET action for ARC-AGI."""
        obs_list, info_list = self.envs.reset()
        
        self.memory.reset(batch_size=len(obs_list))
        
        if not self.initial_reset_done:
            reset_actions = [0] * len(obs_list)
            reset_action_data = [None] * len(obs_list)
            obs_list, _, _, info_list = self.envs.step(reset_actions, reset_action_data)
            self.initial_reset_done = True
        
        observations = self._format_observations(obs_list, info_list, init=True)
        
        self.current_obs = obs_list
        # Store text-only observations for history (without <image> tags)
        self.pre_text_obs = self._build_text_only_obs(obs_list, info_list)
        
        self.current_states = [info['state'] for info in info_list]
        
        return observations, info_list
    
    def step(self, text_actions: List[str]):
        """Execute text actions in the environment.
        
        Mimics random_agent logic: checks if state is NOT_PLAYED or GAME_OVER,
        and if so, sends RESET action instead of using LLM-generated action.
        """
        actions, valids, action_data_list = self.projection_f(text_actions)
        
        for i in range(len(actions)):
            if self.current_states[i] in ['NOT_PLAYED', 'GAME_OVER']:
                actions[i] = 0
                action_data_list[i] = None
                valids[i] = True
        
        next_obs_list, reward_list, done_list, info_list = self.envs.step(actions, action_data_list)
        
        # Store text observations and text actions for history (following Sokoban pattern)
        # self.pre_text_obs contains text-only descriptions (no <image> tags) from previous step
        # text_actions contains the text actions taken (e.g., "<answer>(4, 32)</answer>")
        self.memory.store({
            'text_obs': self.pre_text_obs,
            'action': text_actions
        })
        
        for i, info in enumerate(info_list):
            info['is_action_valid'] = valids[i]
        
        next_observations = self._format_observations(next_obs_list, info_list)
        
        self.current_obs = next_obs_list
        # Update pre_text_obs for next iteration - store text-only version without <image> tags
        self.pre_text_obs = self._build_text_only_obs(next_obs_list, info_list)
        self.current_states = [info['state'] for info in info_list]
        
        rewards = to_numpy(reward_list)
        dones = to_numpy(done_list)
        
        return next_observations, rewards, dones, info_list
    
    def _format_observations(self, obs_list, info_list, init=False):
        """Format observations into the expected structure."""
        text_obs = self.build_text_obs(obs_list, info_list, init)
        
        image_obs = []
        anchor_obs = []
        for obs in obs_list:
            image_obs.append(obs['image'])
            anchor_obs.append(obs['grid'][-1])
        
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
            memory_contexts, valid_lens = self.memory.fetch(
                self.config.env.history_length,
                obs_key="text_obs",
                action_key="action"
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
            
            score = info.get('score', 0)
            
            template_name = self.config.env.get('arc_prompt_template', 'ARC_AGI_BASIC_TEMPLATE')
            
            # Build prompt with or without history (following Sokoban pattern)
            if init or self.config.env.history_length <= 0:
                # No history - initial step or history disabled
                template = get_arc_template(template_name, with_history=False)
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
            
            score = info.get('score', 0)
            state = info.get('state', 'UNKNOWN')
            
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
        """Convert grid to text representation."""
        if isinstance(grid, np.ndarray):
            grid = grid.tolist()
        
        if grid and len(grid) > 0 and isinstance(grid[0][0], list):
            grid = grid[0]
        
        text_lines = []
        text_lines.append("Grid representation (each number 0-15 represents a different color):")
        text_lines.append("")
        
        for row in grid:
            row_text = " ".join(f"{cell:2d}" for cell in row)
            text_lines.append(row_text)
        
        return "\n".join(text_lines)
    
    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        """Process batch results for success metrics."""
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item.get('active_masks', True):
                info = total_infos[batch_idx][i]
                won_value = float(info.get('won', False))
                success['success_rate'].append(won_value)
                success['final_score'].append(info.get('score', 0))
                return

