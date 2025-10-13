"""
Example of how to integrate ARCEnv with the verl-agent EnvironmentManager.
This shows how the environment would be used in the actual framework.
"""

import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from functools import partial

# Import base classes from verl-agent
from agent_system.environments.base import EnvironmentManagerBase, to_numpy
from agent_system.environments.env_package.arcagi import ARCEnv, arc_agi_projection


class ARCAGIEnvironmentManager(EnvironmentManagerBase):
    """
    Environment manager for ARC-AGI-3.
    Handles text action conversion and environment interaction.
    """
    
    def __init__(self, envs, projection_f, config):
        # For now, envs is a single ARCEnv instance
        # In future, could be ARCMultiProcessEnv for parallel execution
        super().__init__(envs, projection_f, config)
        self.current_game_id = None
    
    def reset(self, kwargs=None) -> Tuple[Dict[str, Any], List[Dict]]:
        """Reset the environment and return initial observations."""
        obs, info = self.envs.reset()
        
        # Store current game ID
        self.current_game_id = info.get('game_id', 'unknown')
        
        # Build observation dictionary for verl-agent
        observations = {
            'text': self.build_text_obs(obs, info, init=True),
            'image': obs.get('image') if isinstance(obs, dict) else obs,
            'anchor': obs.get('grid') if isinstance(obs, dict) else obs
        }
        
        return observations, [info]
    
    def step(self, text_actions: List[str]) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, List[Dict]]:
        """Execute text actions in the environment."""
        # Convert text actions to environment format
        actions, valids, action_data_list = self.projection_f(text_actions)
        
        # For single environment (later will handle multiple)
        action = actions[0]
        action_data = action_data_list[0]
        
        # Execute action with optional data
        obs, reward, done, info = self.envs.step(action, action_data)
        
        # Add validity info
        info['is_action_valid'] = valids[0]
        
        # Build next observations
        next_observations = {
            'text': self.build_text_obs(obs, info),
            'image': obs.get('image') if isinstance(obs, dict) else obs,
            'anchor': obs.get('grid') if isinstance(obs, dict) else obs
        }
        
        # Convert to numpy arrays for compatibility
        rewards = np.array([reward])
        dones = np.array([done])
        
        return next_observations, rewards, dones, [info]
    
    def build_text_obs(self, obs: Any, info: Dict, init: bool = False) -> List[str]:
        """Build text observation for the model."""
        # This would contain the prompt for the language model
        # For now, just a simple description
        text_parts = []
        
        if init:
            text_parts.append(f"Starting new ARC-AGI game: {self.current_game_id}")
        
        text_parts.append(f"Current score: {info.get('score', 0)}")
        text_parts.append(f"Game state: {info.get('state', 'NOT_FINISHED')}")
        
        if isinstance(obs, dict) and 'grid' in obs:
            grid_shape = obs['grid'].shape
            text_parts.append(f"Grid size: {grid_shape}")
        
        text_parts.append("Available actions: up, down, left, right, space, click at (x, y)")
        
        return ["\n".join(text_parts)]
    
    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        """Process batch results for success metrics."""
        # Find the last entry with active masks
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item.get('active_masks', True):
                info = total_infos[batch_idx][i]
                won_value = float(info.get('won', False))
                success['success_rate'].append(won_value)
                success['final_score'].append(info.get('score', 0))
                return


def example_usage():
    """Example of using ARCEnv with the environment manager."""
    from omegaconf import OmegaConf
    
    # Create mock config
    config = OmegaConf.create({
        'env': {
            'env_name': 'arc-agi-3',
            'history_length': 0
        }
    })
    
    # Create environment
    env = ARCEnv(mode='both', game_id='lp85')
    
    # Create projection function
    projection_f = partial(arc_agi_projection)
    
    # Create environment manager
    env_manager = ARCAGIEnvironmentManager(env, projection_f, config)
    
    # Reset
    observations, infos = env_manager.reset()
    print("Initial observations:")
    print(f"  Text: {observations['text'][0][:100]}...")
    print(f"  Image shape: {observations['image'].shape}")
    print(f"  Grid shape: {observations['anchor'].shape}")
    
    # Test some actions
    test_actions = [
        "click at (4, 32)",
        "up",
        "down",
        "left",
        "right"
    ]
    
    for action_text in test_actions[:3]:  # Test first 3 actions
        print(f"\nExecuting: {action_text}")
        observations, rewards, dones, infos = env_manager.step([action_text])
        
        print(f"  Reward: {rewards[0]}")
        print(f"  Done: {dones[0]}")
        print(f"  Score: {infos[0].get('score', 0)}")
        print(f"  Valid: {infos[0].get('is_action_valid', False)}")
        
        if dones[0]:
            print("Game finished!")
            break
    
    # Cleanup
    env.close()


# Integration function for make_envs in env_manager.py
def make_arc_envs(config):
    """
    Create ARC-AGI environments for integration with verl-agent.
    This would be added to the make_envs function in env_manager.py.
    """
    from omegaconf import OmegaConf
    
    # Get configuration
    resources_per_worker = OmegaConf.to_container(config.env.resources_per_worker, resolve=True)
    group_n = config.env.rollout.n if config.env.rollout.n > 0 else 1
    
    # Environment specific parameters
    env_kwargs = {
        'mode': config.env.get('arc_mode', 'both'),
        'game_id': config.env.get('arc_game_id', None),  # None for random selection
    }
    
    # For now, create single environment
    # TODO: Implement ARCMultiProcessEnv for parallel execution
    _envs = ARCEnv(**env_kwargs)
    _val_envs = ARCEnv(**env_kwargs)
    
    # Create projection function
    projection_f = partial(arc_agi_projection)
    
    # Create environment managers
    envs = ARCAGIEnvironmentManager(_envs, projection_f, config)
    val_envs = ARCAGIEnvironmentManager(_val_envs, projection_f, config)
    
    return envs, val_envs


if __name__ == "__main__":
    example_usage()
