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

import ray
import gym
import numpy as np

# -----------------------------------------------------------------------------
# Ray remote worker actor -----------------------------------------------------
# -----------------------------------------------------------------------------

class WebshopWorker:
    """Ray remote actor that replaces the worker function.
    Each actor hosts a *WebAgentTextEnv* instance.
    """
    
    def __init__(self, seed, env_kwargs):
        # Lazy import avoids CUDA initialisation issues
        import sys
        import os
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), 'webshop'))
        sys.path.append(project_root)
        from web_agent_site.envs import WebAgentTextEnv  # noqa: WPS433 (runtime import)
        
        # Extract persistence flag before passing to env
        self.persistence_enabled = env_kwargs.pop('persistence_enabled', False)
        self.first_reset_done = False
        self.current_session_idx = None
        self.completed = False  # Track if episode is done (need reset on next training step)
        
        # Episode length tracking for persistence mode
        self.episode_step_count = 0  # Steps in current episode
        self.completed_episode_lengths = []  # Buffer for completed episodes
        
        # Max steps per env and forced reset penalty (persistence mode)
        self.max_steps_per_env = env_kwargs.pop('max_steps_per_env', None)
        self.enable_forced_reset_penalty = env_kwargs.pop('enable_forced_reset_penalty', False)
        self.forced_reset_penalty_value = env_kwargs.pop('forced_reset_penalty_value', -1.0)
        self.forced_reset_count = 0  # Track forced resets for metrics
        
        env_kwargs['seed'] = seed
        self.env = gym.make('WebAgentTextEnv-v0', **env_kwargs)
    
    def step(self, action):
        """Execute a step in the environment"""
        obs, reward, done, info = self.env.step(action)
        
        # Increment episode step counter
        self.episode_step_count += 1
        
        info = dict(info or {})  # make a *copy* so we can mutate safely
        info['available_actions'] = self.env.get_available_actions()
        info['task_score'] = reward
        info['forced_reset'] = False  # Default: not a forced reset

        # Redefine reward. We only use rule-based reward - win for 10, lose for 0.
        if done and reward == 1.0:
            info['won'] = True
            reward = 10.0
        else:
            info['won'] = False
            reward = 0
        
        # Force reset if max_steps_per_env reached and episode not naturally completed
        # Penalty is applied because: if we're inside 'if not done:', the agent did not win
        # (won=True only happens when done=True and reward=1.0 from env)
        if self.max_steps_per_env is not None and self.episode_step_count >= self.max_steps_per_env:
            if not done:
                done = True
                info['forced_reset'] = True
                self.forced_reset_count += 1
                if self.enable_forced_reset_penalty:
                    reward += self.forced_reset_penalty_value
        
        # Track completion for persistence - reset on next training step when done=True
        # (regardless of won status, since "Buy Now" is terminal)
        if done:
            # Record completed episode length
            self.completed_episode_lengths.append(self.episode_step_count)
            self.completed = True
            info['true_episode_length'] = self.episode_step_count

        return obs, reward, done, info
    
    def reset(self, idx, skip_reset=False):
        """Reset the environment with given session index.
        
        Args:
            idx: Session index (goal) to use. Ignored if skip_reset=True and not completed.
            skip_reset: If True and persistence is enabled, skip reset unless completed.
        
        Returns:
            obs: Current observation
            info: Dict containing 'available_actions', 'won', 'did_reset' (True if actual reset)
        """
        # Persistence path: skip reset if enabled, initialized, and NOT completed
        if skip_reset and self.first_reset_done and self.persistence_enabled:
            if self.completed:
                # Environment completed (done=True occurred), do actual reset with new goal
                self.completed = False
                # Fall through to normal reset below
            else:
                # Continue from current state without reset
                obs = self.env.observation  # Use property access
                info = {
                    'available_actions': self.env.get_available_actions(),
                    'won': False,
                    'did_reset': False  # Indicate we skipped reset
                }
                return obs, info
        
        # Normal reset path
        obs, info = self.env.reset(session=idx)
        self.current_session_idx = idx
        self.first_reset_done = True
        self.completed = False
        self.episode_step_count = 0  # Reset episode step counter for new episode
        info = dict(info or {})
        info['available_actions'] = self.env.get_available_actions()
        info['won'] = False
        info['did_reset'] = True  # Indicate actual reset occurred
        return obs, info
    
    def render(self, mode_for_render):
        """Render the environment"""
        rendered = self.env.render(mode=mode_for_render)
        return rendered
    
    def get_available_actions(self):
        """Get available actions"""
        return self.env.get_available_actions()
    
    def get_goals(self):
        """Get environment goals"""
        return self.env.server.goals
    
    def get_episode_statistics(self, clear=True):
        """Get completed episode lengths and forced reset count.
        
        Args:
            clear: If True, clear the buffer after reading
        
        Returns:
            Dict with 'lengths' (List[int]) and 'forced_resets' (int)
        """
        lengths = self.completed_episode_lengths.copy()
        forced_count = self.forced_reset_count
        if clear:
            self.completed_episode_lengths = []
            self.forced_reset_count = 0
        return {'lengths': lengths, 'forced_resets': forced_count}
    
    def close(self):
        """Close the environment"""
        self.env.close()


# -----------------------------------------------------------------------------
# Vectorised Ray environment --------------------------------------------------
# -----------------------------------------------------------------------------

class WebshopMultiProcessEnv(gym.Env):
    """A vectorised, Ray-based wrapper around *WebAgentTextEnv*.

    ``info`` dictionaries returned by :py:meth:`step` **and** :py:meth:`reset`
    automatically contain the key ``'available_actions'`` so downstream RL code
    can obtain the *legal* action set without extra IPC overhead.
    """
    def __init__(
        self,
        seed: int,
        env_num: int,
        group_n: int,
        resources_per_worker: dict,
        is_train: bool = True,
        env_kwargs: dict = None,
    ) -> None:
        super().__init__()

        # Initialize Ray if not already initialized
        if not ray.is_initialized():
            ray.init()

        self.group_n = group_n
        self.env_num = env_num
        self.num_processes = env_num * group_n
        self.is_train = is_train
        if not is_train: assert group_n == 1

        self._rng = np.random.RandomState(seed)

        self._env_kwargs = env_kwargs if env_kwargs is not None else {'observation_mode': 'text', 'num_products': None}

        # -------------------------- Ray actors setup --------------------------
        env_worker = ray.remote(**resources_per_worker)(WebshopWorker)
        self._workers = []
        for i in range(self.num_processes):
            worker = env_worker.remote(seed + (i // self.group_n), self._env_kwargs)
            self._workers.append(worker)

        # Get goals from the first worker
        goals_future = self._workers[0].get_goals.remote()
        goals = ray.get(goals_future)

        # ------- original ----------#
        # if args.num is None:
        #     if split == 'test':
        #         self.goal_idxs = range(500)
        #     elif split == 'eval':
        #         self.goal_idxs = range(500, 1500)
        #     elif split == 'train':
        #         self.goal_idxs = range(1500, len(self.env.server.goals))
        # else:
        #     self.goal_idxs = range(len(self.env.server.goals))

        if not self.is_train:
            self.goal_idxs = range(500)
        else:
            self.goal_idxs = range(500, len(goals))
            
        print(self.goal_idxs)

    # ------------------------------------------------------------------
    # Base API ----------------------------------------------------------
    # ------------------------------------------------------------------

    def step(self, actions: list[str]):
        if len(actions) != self.num_processes:
            raise ValueError(
                f'Expected {self.num_processes} actions, got {len(actions)}',
            )

        # Send step commands to all workers
        futures = []
        for worker, action in zip(self._workers, actions):
            future = worker.step.remote(action)
            futures.append(future)

        # Collect results
        results = ray.get(futures)
        obs_list, reward_list, done_list, info_list = [], [], [], []
        for obs, reward, done, info in results:
            obs_list.append(obs)
            reward_list.append(reward)
            done_list.append(done)
            info_list.append(info)

        return obs_list, reward_list, done_list, info_list

    def reset(self, skip_reset=False):
        """Reset environments.
        
        Args:
            skip_reset: If True, workers decide individually whether to reset
                        based on their persistence_enabled and completed status.
                        Workers that are completed will get new goals.
        """
        # Always generate goal indices (needed for completed workers in skip_reset mode)
        idx = self._rng.choice(self.goal_idxs, size=self.env_num, replace=False)
        idx = np.repeat(idx, self.group_n).tolist()

        # Send reset commands to all workers
        futures = []
        for worker, i in zip(self._workers, idx):
            future = worker.reset.remote(i, skip_reset=skip_reset)
            futures.append(future)

        # Collect results
        results = ray.get(futures)
        obs_list, info_list = [], []
        for obs, info in results:
            obs_list.append(obs)
            info_list.append(info)

        return obs_list, info_list

    # ------------------------------------------------------------------
    # Convenience helpers ----------------------------------------------
    # ------------------------------------------------------------------

    def render(self, mode: str = 'text', env_idx: int = None):
        if env_idx is not None:
            future = self._workers[env_idx].render.remote(mode)
            return ray.get(future)

        futures = []
        for worker in self._workers:
            future = worker.render.remote(mode)
            futures.append(future)
        
        return ray.get(futures)
    
    def get_episode_statistics(self, clear=True):
        """Aggregate episode statistics from all workers.
        
        Args:
            clear: If True, clear worker buffers after reading
        
        Returns:
            Dict with episode statistics or None if no completions
        """
        futures = []
        for worker in self._workers:
            future = worker.get_episode_statistics.remote(clear=clear)
            futures.append(future)
        
        results = ray.get(futures)
        
        # Flatten all episode lengths and sum forced resets from all workers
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

    # ------------------------------------------------------------------
    # Clean‑up ----------------------------------------------------------
    # ------------------------------------------------------------------

    def close(self):
        if getattr(self, '_closed', False):
            return

        # Close all workers and kill Ray actors
        close_futures = []
        for worker in self._workers:
            future = worker.close.remote()
            close_futures.append(future)
        
        # Wait for all workers to close
        ray.get(close_futures)
        
        # Kill all Ray actors
        for worker in self._workers:
            ray.kill(worker)
            
        self._closed = True

    def __del__(self):  # noqa: D401
        self.close()


# -----------------------------------------------------------------------------
# Factory helper --------------------------------------------------------------
# -----------------------------------------------------------------------------

def build_webshop_envs(
    seed: int,
    env_num: int,
    group_n: int,
    resources_per_worker: dict,
    is_train: bool = True,
    env_kwargs: dict = None,
):
    """Mirror *build_sokoban_envs* so higher‑level code can swap seamlessly."""
    return WebshopMultiProcessEnv(
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        resources_per_worker=resources_per_worker,
        is_train=is_train,
        env_kwargs=env_kwargs,
    )