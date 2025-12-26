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

import os
import yaml
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import torchvision.transforms as T
import ray

from agent_system.environments.env_package.alfworld.alfworld.agents.environment import get_environment

ALF_ACTION_LIST=["pass", "goto", "pick", "put", "open", "close", "toggle", "heat", "clean", "cool", "slice", "inventory", "examine", "look"]
# ALF_ITEM_LIST =

def load_config_file(path):
    assert os.path.exists(path), "Invalid config file"
    with open(path) as reader:
        config = yaml.safe_load(reader)
    return config

def get_obs_image(env):
    transform = T.Compose([T.ToTensor()])
    current_frames = env.get_frames()
    image_tensors = [transform(i).cuda() for i in current_frames]
    for i in range(len(image_tensors)):
        image_tensors[i] = image_tensors[i].permute(1, 2, 0)
        image_tensors[i]*= 255
        image_tensors[i] = image_tensors[i].int()
        image_tensors[i] = image_tensors[i][:,:,[2,1,0]]
    image_tensors = torch.stack(image_tensors, dim=0)
    return image_tensors

def compute_reward(info, multi_modal=False):
    if multi_modal:
        reward = 10.0 * float(info['won']) + float(info['goal_condition_success_rate'])
    else:
        reward = 10.0 * float(info['won'])
    return reward


class AlfworldWorker:
    """
    Ray remote actor that replaces the worker function.
    Each actor holds one environment instance.
    """
    
    def __init__(self, config, seed, base_env, env_kwargs):
        print(f"[DEBUG] AlfworldWorker.__init__(): Starting initialization with seed {seed}")
        print(f"[DEBUG] AlfworldWorker.__init__(): About to call base_env.init_env()")
        self.env = base_env.init_env(batch_size=1)  # Each worker holds only one sub-environment
        print(f"[DEBUG] AlfworldWorker.__init__(): base_env.init_env() completed")
        print(f"[DEBUG] AlfworldWorker.__init__(): About to seed environment")
        self.env.seed(seed)
        print(f"[DEBUG] AlfworldWorker.__init__(): Initialization completed successfully")
        
        # Store config and base_env for load_and_reset synchronization
        self.config = config
        self.base_env = base_env
        self.seed = seed
        
        # Persistence support
        self.persistence_enabled = env_kwargs.pop('persistence_enabled', False)
        self.first_reset_done = False
        self.completed = False
        self.last_text_obs = None
        self.last_info = None
        
        # Episode length tracking
        self.episode_step_count = 0
        self.completed_episode_lengths = []
        
        # Max steps per env and forced reset penalty (persistence mode)
        self.max_steps_per_env = env_kwargs.pop('max_steps_per_env', None)
        self.enable_forced_reset_penalty = env_kwargs.pop('enable_forced_reset_penalty', False)
        self.forced_reset_penalty_value = env_kwargs.pop('forced_reset_penalty_value', -1.0)
        self.forced_reset_count = 0  # Track forced resets for metrics
        
        # Store multi_modal flag for reward computation
        self.multi_modal = (config['env']['type'] == 'AlfredThorEnv')
    
    def step(self, action):
        """Execute a step in the environment"""
        # In persistence mode, a completed environment must not be stepped again.
        # The rollout loop continues calling step() for all envs; we keep the env
        # stable and return the last cached observation/info with done=True.
        if self.persistence_enabled and self.completed:
            obs = [self.last_text_obs]
            info_flat = dict(self.last_info or {})
            info_flat['observation_text'] = obs[0]
            info_flat['forced_reset'] = False
            infos = {}
            for k in list(info_flat.keys()):
                infos[k] = [info_flat[k]]
            dones = [True]
            scores = [0]
            infos['observation_text'] = obs
            return obs, scores, dones, infos

        actions = [action] 
        
        obs, scores, dones, infos = self.env.step(actions)
        
        # Flatten info for local storage
        info_flat = {}
        for k, v in infos.items():
            try:
                info_flat[k] = v[0]
            except Exception:
                info_flat[k] = v
        info_flat['observation_text'] = obs[0]
        info_flat['forced_reset'] = False  # Default: not a forced reset
        
        # Increment episode counter
        self.episode_step_count += 1
        
        # Store last observation/info for skip_reset path
        self.last_text_obs = obs[0]
        self.last_info = info_flat
        
        # Check if agent won (for forced reset penalty logic)
        won = info_flat['won'] if 'won' in info_flat else False
        
        # Force reset if max_steps_per_env reached and episode not naturally completed
        # Only apply forced reset penalty if agent did NOT win (no reward earned)
        if self.max_steps_per_env is not None and self.episode_step_count >= self.max_steps_per_env:
            if not dones[0]:
                dones = [True]  # Force done
                info_flat['forced_reset'] = True
                infos['forced_reset'] = [True]
                self.forced_reset_count += 1
                # Apply penalty only if enabled AND agent did not win
                if self.enable_forced_reset_penalty and not won:
                    # scores is a list, we need to modify it
                    # Note: AlfWorld uses compute_reward() in AlfworldEnvs.step() for actual reward
                    # We add a flag here, actual penalty applied in AlfworldEnvs.step()
                    info_flat['apply_forced_reset_penalty'] = True
                    infos['apply_forced_reset_penalty'] = [True]

        # Track completion
        if dones[0]:
            self.completed_episode_lengths.append(self.episode_step_count)
            self.completed = True
            infos['true_episode_length'] = [self.episode_step_count]
            info_flat['true_episode_length'] = self.episode_step_count
        
        infos['observation_text'] = obs
        return obs, scores, dones, infos
    
    def reset(self, skip_reset=False):
        """Reset the environment with optional skip for persistence."""
        print("[DEBUG] AlfworldWorker.reset(): Starting environment reset")
        if skip_reset and self.first_reset_done and self.persistence_enabled and not self.completed:
            # Skip reset, return current observation
            obs = [self.last_text_obs]
            info = dict(self.last_info or {})
            info['did_reset'] = False
            for k in list(info.keys()):
                info[k] = [info[k]]
            return obs, info
        
        # Actual reset
        obs, infos = self.env.reset()
        print("[DEBUG] AlfworldWorker.reset(): Environment reset completed")
        self.first_reset_done = True
        self.completed = False
        self.episode_step_count = 0
        self.last_text_obs = obs[0]
        
        # Flatten for storage
        info_flat = {}
        for k, v in infos.items():
            try:
                info_flat[k] = v[0]
            except Exception:
                info_flat[k] = v
        info_flat['observation_text'] = obs[0]
        self.last_info = info_flat

        infos['observation_text'] = obs
        infos['did_reset'] = [True]
        return obs, infos
    
    def load_and_reset(self, gamefile: str):
        """Load a specific game file and reset. Used for synchronization.
        
        Creates a new gym environment registered with only the specified game file,
        replacing the current environment.
        """
        import textworld
        import textworld.gym
        from agent_system.environments.env_package.alfworld.alfworld.agents.environment.alfred_tw_env import (
            AlfredDemangler, AlfredInfos
        )
        
        # Close old environment if it exists
        if self.env is not None:
            self.env.close()
        
        # Create wrappers for the new environment
        domain_randomization = self.config["env"]["domain_randomization"]
        alfred_demangler = AlfredDemangler(shuffle=domain_randomization)
        wrappers = [alfred_demangler, AlfredInfos]
        
        # Register a new Gym environment with only the specific game file
        request_infos = textworld.EnvInfos(won=True, admissible_commands=True, extras=["gamefile"])
        training_method = self.config["general"]["training_method"]
        
        if training_method == "dqn":
            max_nb_steps_per_episode = self.config["rl"]["training"]["max_nb_steps_per_episode"]
        elif training_method == "dagger":
            max_nb_steps_per_episode = self.config["dagger"]["training"]["max_nb_steps_per_episode"]
        else:
            max_nb_steps_per_episode = 100  # Default fallback
        
        env_id = textworld.gym.register_games(
            [gamefile],  # Single game file
            request_infos,
            batch_size=1,
            asynchronous=True,
            max_episode_steps=max_nb_steps_per_episode,
            wrappers=wrappers
        )
        
        # Create the new environment
        self.env = textworld.gym.make(env_id)
        self.env.seed(self.seed)
        
        # Reset the new environment
        obs, infos = self.env.reset()
        
        self.first_reset_done = True
        self.completed = False
        self.episode_step_count = 0
        self.last_text_obs = obs[0]
        
        info_flat = {}
        for k, v in infos.items():
            info_flat[k] = v[0] if hasattr(v, '__getitem__') else v
        info_flat['observation_text'] = obs[0]
        info_flat['extra.gamefile'] = gamefile
        self.last_info = info_flat
        
        infos['observation_text'] = obs
        infos['did_reset'] = [True]
        infos['extra.gamefile'] = [gamefile]
        return obs, infos
    
    def get_episode_statistics(self, clear=True):
        """Get completed episode lengths and forced reset count.
        
        Returns:
            Dict with 'lengths' (List[int]) and 'forced_resets' (int)
        """
        lengths = self.completed_episode_lengths.copy()
        forced_count = self.forced_reset_count
        if clear:
            self.completed_episode_lengths = []
            self.forced_reset_count = 0
        return {'lengths': lengths, 'forced_resets': forced_count}
    
    def getobs(self):
        """Get current observation image"""
        image = get_obs_image(self.env)
        image = image.cpu()  
        return image

class AlfworldEnvs(gym.Env):
    def __init__(self, alf_config_path, seed, env_num, group_n, resources_per_worker, is_train=True, env_kwargs={}):
        super().__init__()
        
        # Initialize Ray if not already initialized
        if not ray.is_initialized():
            ray.init()
            
        eval_dataset = env_kwargs.get('eval_dataset', 'eval_in_distribution')
        config = load_config_file(alf_config_path)
        env_type = config['env']['type']
        base_env = get_environment(env_type)(config, train_eval='train' if is_train else eval_dataset)
        self.multi_modal = (env_type == 'AlfredThorEnv')
        self.num_processes = env_num * group_n
        self.group_n = group_n
        
        # Extract persistence config before passing to workers
        self.persistence_enabled = env_kwargs.pop('persistence_enabled', False)
        max_steps_per_env = env_kwargs.pop('max_steps_per_env', None)
        enable_forced_reset_penalty = env_kwargs.pop('enable_forced_reset_penalty', False)
        forced_reset_penalty_value = env_kwargs.pop('forced_reset_penalty_value', -1.0)
        
        # Store penalty config for use in step()
        self.enable_forced_reset_penalty = enable_forced_reset_penalty
        self.forced_reset_penalty_value = forced_reset_penalty_value

        # Create Ray remote actors instead of processes
        print(f"[DEBUG] AlfworldEnvs.__init__(): About to create {self.num_processes} workers with resources: {resources_per_worker}")
        env_worker = ray.remote(**resources_per_worker)(AlfworldWorker)
        self.workers = []
        worker_env_kwargs = {
            'persistence_enabled': self.persistence_enabled,
            'max_steps_per_env': max_steps_per_env,
            'enable_forced_reset_penalty': enable_forced_reset_penalty,
            'forced_reset_penalty_value': forced_reset_penalty_value,
        }
        for i in range(self.num_processes):
            print(f"[DEBUG] AlfworldEnvs.__init__(): Creating worker {i}/{self.num_processes}")
            worker = env_worker.remote(config, seed + (i // self.group_n), base_env, dict(worker_env_kwargs))
            self.workers.append(worker)
            print(f"[DEBUG] AlfworldEnvs.__init__(): Worker {i} created successfully")

        self.prev_admissible_commands = [None for _ in range(self.num_processes)]

    def step(self, actions):
        assert len(actions) == self.num_processes, \
            "The num of actions must be equal to the num of processes"

        # Send step commands to all workers
        futures = []
        for i, worker in enumerate(self.workers):
            future = worker.step.remote(actions[i])
            futures.append(future)

        # Collect results
        text_obs_list = []
        image_obs_list = []
        rewards_list = []
        dones_list = []
        info_list = []

        results = ray.get(futures)
        for i, (obs, scores, dones, info) in enumerate(results):
            for k in info.keys():
                info[k] = info[k][0]

            text_obs_list.append(obs[0])
            dones_list.append(dones[0])
            info_list.append(info)

            self.prev_admissible_commands[i] = info['admissible_commands']
            reward = compute_reward(info, self.multi_modal)
            
            # Apply forced reset penalty if flagged by worker
            # Penalty only applied if agent did NOT win (reward == 0)
            if info.get('apply_forced_reset_penalty', False) and reward == 0:
                reward += self.forced_reset_penalty_value
            
            rewards_list.append(reward)

        if self.multi_modal:
            image_obs_list = self.getobs()
        else:
            image_obs_list = None

        return text_obs_list, image_obs_list, rewards_list, dones_list, info_list

    def reset(self, skip_reset=False):
        """
        Send the reset command to all workers at once and collect initial obs/info from each environment.
        """
        print(f"[DEBUG] AlfworldEnvs.reset(): Starting reset for {len(self.workers)} workers")
        text_obs_list = []
        image_obs_list = []
        info_list = []

        # Send reset commands to all workers
        futures = []
        for i, worker in enumerate(self.workers):
            print(f"[DEBUG] AlfworldEnvs.reset(): Sending reset to worker {i}")
            future = worker.reset.remote(skip_reset=skip_reset)
            futures.append(future)

        print(f"[DEBUG] AlfworldEnvs.reset(): Waiting for {len(futures)} workers to complete reset")
        # Collect results
        results = ray.get(futures)
        print("[DEBUG] AlfworldEnvs.reset(): All workers completed reset")
        for i, (obs, info) in enumerate(results):
            for k in info.keys():
                info[k] = info[k][0] 
            text_obs_list.append(obs[0])
            self.prev_admissible_commands[i] = info['admissible_commands']
            info_list.append(info)

        if self.multi_modal:
            image_obs_list = self.getobs()
        else:
            image_obs_list = None

        return text_obs_list, image_obs_list, info_list

    def getobs(self):
        """
        Ask each worker to return its current frame image.
        Usually needed only for multi-modal environments; otherwise can return None.
        """
        futures = []
        for worker in self.workers:
            future = worker.getobs.remote()
            futures.append(future)

        images = ray.get(futures)
        return images

    @property
    def get_admissible_commands(self):
        """
        Simply return the prev_admissible_commands stored by the main process.
        You could also design it to fetch after each step or another method.
        """
        return self.prev_admissible_commands

    def reset_single_env(self, env_id: int, gamefile: str = None):
        """Reset a specific worker, optionally loading a specific game file."""
        if gamefile is not None:
            future = self.workers[env_id].load_and_reset.remote(gamefile)
        else:
            future = self.workers[env_id].reset.remote(skip_reset=False)
        
        obs, info = ray.get(future)
        
        for k in info.keys():
            info[k] = info[k][0]
        self.prev_admissible_commands[env_id] = info['admissible_commands']
        
        return obs[0], info

    def step_single_env(self, env_id: int, action: str):
        """Step a specific worker."""
        future = self.workers[env_id].step.remote(action)
        obs, scores, dones, info = ray.get(future)
        
        for k in info.keys():
            info[k] = info[k][0]
        self.prev_admissible_commands[env_id] = info['admissible_commands']
        
        reward = compute_reward(info, self.multi_modal)
        
        return obs[0], reward, dones[0], info

    def reset_envs_batch(self, env_ids, gamefiles=None):
        """
        Reset multiple specific environments in parallel.
        
        Args:
            env_ids: List of environment indices to reset
            gamefiles: Optional list of gamefiles (one per env_id, or None to use default reset)
        
        Returns:
            Dict[int, Tuple[str, dict]]: Mapping from env_id to (obs, info)
        """
        futures = []
        for i, env_id in enumerate(env_ids):
            gf = gamefiles[i] if gamefiles else None
            if gf is not None:
                future = self.workers[env_id].load_and_reset.remote(gf)
            else:
                future = self.workers[env_id].reset.remote(skip_reset=False)
            futures.append((env_id, future))
        
        ray_futures = [f for _, f in futures]
        results = ray.get(ray_futures)
        
        result_dict = {}
        for idx, (env_id, _) in enumerate(futures):
            obs, info = results[idx]
            for k in info.keys():
                info[k] = info[k][0]
            self.prev_admissible_commands[env_id] = info['admissible_commands']
            result_dict[env_id] = (obs[0], info)
        
        return result_dict

    def step_envs_batch(self, env_actions):
        """
        Step multiple specific environments in parallel.
        
        Args:
            env_actions: Dict mapping env_id to action string
        
        Returns:
            Dict[int, Tuple[str, float, bool, dict]]: Mapping from env_id to (obs, reward, done, info)
        """
        futures = []
        for env_id, action in env_actions.items():
            future = self.workers[env_id].step.remote(action)
            futures.append((env_id, future))
        
        ray_futures = [f for _, f in futures]
        results = ray.get(ray_futures)
        
        result_dict = {}
        for idx, (env_id, _) in enumerate(futures):
            obs, scores, dones, info = results[idx]
            for k in info.keys():
                info[k] = info[k][0]
            self.prev_admissible_commands[env_id] = info['admissible_commands']
            reward = compute_reward(info, self.multi_modal)
            result_dict[env_id] = (obs[0], reward, dones[0], info)
        
        return result_dict

    def close(self):
        """
        Close all workers
        """
        # Kill all Ray actors
        for worker in self.workers:
            ray.kill(worker)

    def get_episode_statistics(self, clear=True):
        """Aggregate episode statistics from all workers."""
        futures = []
        for worker in self.workers:
            future = worker.get_episode_statistics.remote(clear=clear)
            futures.append(future)
        
        results = ray.get(futures)
        all_episode_lengths = []
        total_forced_resets = 0
        for worker_stats in results:
            all_episode_lengths.extend(worker_stats['lengths'])
            total_forced_resets += worker_stats['forced_resets']
        
        if not all_episode_lengths:
            return None
        
        return {
            'episode_lengths': all_episode_lengths,
            'num_completed': len(all_episode_lengths),
            'mean_length': np.mean(all_episode_lengths),
            'min_length': np.min(all_episode_lengths),
            'max_length': np.max(all_episode_lengths),
            'forced_resets': total_forced_resets,
        }

def build_alfworld_envs(alf_config_path, seed, env_num, group_n, resources_per_worker, is_train=True, env_kwargs={}):
    return AlfworldEnvs(alf_config_path, seed, env_num, group_n, resources_per_worker, is_train, env_kwargs)