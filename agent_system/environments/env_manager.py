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

from typing import List, Tuple, Dict, Union, Any
from collections import defaultdict
import torch
import numpy as np
from functools import partial
import os
from agent_system.environments.prompts import *
from agent_system.environments.prompts.arc_agi import ARC_AGI_BASIC_TEMPLATE, get_arc_template
from agent_system.environments.base import EnvironmentManagerBase, to_numpy
from agent_system.memory import SimpleMemory, SearchMemory
from agent_system.environments.arc_env_manager import ARCEnvironmentManager
from omegaconf import OmegaConf

def parse_gamefile(infos):
    gamefile = []
    for info in infos:
        if 'extra.gamefile' in info:
            gamefile.append(info['extra.gamefile'])
        else:
            gamefile.append(None)
    return gamefile

def set_gamefile(infos, gamefile):
    for i in range(len(infos)):
        if 'extra.gamefile' in infos[i]:
            infos[i]['extra.gamefile'] = gamefile[i]
        else:
            infos[i]['extra.gamefile'] = None
    return infos


class SearchEnvironmentManager(EnvironmentManagerBase):
    """
    EnvironmentManager for SearchEnv.
    """
    def __init__(self, envs, projection_f, config):
        self.memory = SearchMemory()
        super().__init__(envs, projection_f, config)

    def reset(self, kwargs) -> Tuple[Dict[str, Any], List[Dict]]:
        obs, infos = self.envs.reset(kwargs=kwargs)
        self.tasks = obs

        self.memory.reset(batch_size=len(obs))

        observations = {
            "text": self.build_text_obs(obs, init=True),
            "image": None,
            "anchor": obs.copy()
        }
        
        return observations, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)
        next_obs, rewards, dones, infos = self.envs.step(actions)
        self.memory.store({
            "search": actions,
            "information": next_obs,
        })

        next_observations = {
            "text": self.build_text_obs(next_obs),
            "image": None,
            "anchor": next_obs.copy()
        }
        
        for i, info in enumerate(infos):
            info["is_action_valid"] = to_numpy(valids[i])

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos
    
    def get_episode_statistics(self, clear=True):
        """Get episode statistics from underlying environments (if supported)."""
        if hasattr(self.envs, 'get_episode_statistics'):
            return self.envs.get_episode_statistics(clear=clear)
        return None

    def build_text_obs(
        self,
        text_obs: List[str],
        init: bool = False
    ) -> List[str]:
        postprocess_text_obs: List[str] = []

        if not init and self.config.env.history_length > 0:
            memory_ctx, _ = self.memory.fetch(
                self.config.env.history_length,
                obs_key="information",
                action_key="search"
            )

        for i in range(len(text_obs)):
            if init or self.config.env.history_length <= 0:
                obs_i = SEARCH_TEMPLATE_NO_HIS.format(
                    task_description=self.tasks[i]
                )
            else:
                obs_i = SEARCH_TEMPLATE.format(
                    task_description=self.tasks[i],
                    memory_context=memory_ctx[i],
                    step_count=len(self.memory[i]),
                )
            postprocess_text_obs.append(obs_i)

        return postprocess_text_obs


    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        # Find the last entry with active masks
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info['won'])
                success['success_rate'].append(won_value)
                
                data_source = info.get("data_source")
                success[f"{data_source}_success_rate"].append(won_value)
                return  # Exit after finding the first active mask
            

class AlfWorldEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)
        
        # Persistence support
        self.persistence_enabled = self.config.env.get('enable_persistence', False)
        self.first_reset_done = False
        self.tasks = []
        
        # Action history tracking for state diversity
        self.current_action_histories = []  # List[List[str]] - one list per environment
        self.current_obs = []               # List[str] - current text observations
        self.completed_flags = []           # List[bool] - track which envs are done
        
        # Synchronization support
        self.synchronizer = None            # Set by trainer if sync enabled
        self.current_training_step = 0      # Set by trainer during sync
    
    def reset(self, kwargs):
        print("[DEBUG] AlfWorldEnvironmentManager.reset(): Starting")
        print("[DEBUG] AlfWorldEnvironmentManager.reset(): About to call self.envs.reset()")
        
        skip_reset = self.persistence_enabled and self.first_reset_done
        text_obs, image_obs, infos = self.envs.reset(skip_reset=skip_reset)
        print(f"[DEBUG] AlfWorldEnvironmentManager.reset(): self.envs.reset() completed, got {len(text_obs)} observations")
        
        if not skip_reset:
            # First reset: initialize everything
            self.gamefile = parse_gamefile(infos)
            self.memory.reset(batch_size=len(text_obs))
            self.tasks = []
            self.extract_task(text_obs)
            
            # Initialize action histories and completed flags
            self.current_action_histories = [[] for _ in range(len(text_obs))]
            self.completed_flags = [False for _ in range(len(text_obs))]
            
            # Initialize synchronizer with initial observations
            if self.synchronizer is not None:
                for i in range(len(text_obs)):
                    self.synchronizer.update_observation(i, text_obs[i])
                    self.synchronizer.update_completed(i, False)
                    self.synchronizer.clear_action_sequence(i)
        else:
            # Mixed: update tasks for environments that actually reset
            # GRPO FIX: When any env in a group resets, reset ALL envs in that group
            # to maintain the invariant that all envs in a group have the same task
            group_size = self.envs.group_n
            num_envs = len(text_obs)
            num_groups = num_envs // group_size
            
            # Step 1: Identify groups that need full reset and find source gamefile
            groups_needing_reset = {}  # group_idx -> (source_env_id, source_gamefile)
            for i, info in enumerate(infos):
                if 'did_reset' in info and info['did_reset']:
                    group_idx = i // group_size
                    if group_idx not in groups_needing_reset:
                        # Use first reset env in group as source
                        source_gamefile = info['extra.gamefile'] if 'extra.gamefile' in info else None
                        groups_needing_reset[group_idx] = (i, source_gamefile)
            
            if groups_needing_reset:
                print(f"[DEBUG] AlfWorldEnvironmentManager.reset(): Groups needing full reset: {list(groups_needing_reset.keys())}")
            
            # Step 2: Reset all other envs in affected groups to the same gamefile
            for group_idx, (source_env_id, source_gamefile) in groups_needing_reset.items():
                group_start = group_idx * group_size
                group_end = group_start + group_size
                
                for i in range(group_start, group_end):
                    if i != source_env_id and source_gamefile is not None:
                        # This env didn't reset naturally but needs to reset to match group
                        print(f"[DEBUG] AlfWorldEnvironmentManager.reset(): Force resetting env {i} to match group {group_idx} (source={source_env_id})")
                        new_obs, new_info = self.envs.reset_single_env(i, gamefile=source_gamefile)
                        text_obs[i] = new_obs
                        infos[i] = new_info
                        infos[i]['did_reset'] = True
                        infos[i]['group_force_reset'] = True  # Mark as force-reset for debugging
            
            # Step 3: Process all envs that did reset (natural or forced)
            for i, info in enumerate(infos):
                if 'did_reset' in info and info['did_reset']:
                    self.tasks[i] = self._extract_single_task(text_obs[i])
                    self.memory.clear_single_env(i)
                    # Clear action history and reset completed flag
                    self.current_action_histories[i] = []
                    self.completed_flags[i] = False
                    # Update gamefile for the reset environment
                    if 'extra.gamefile' in info and info['extra.gamefile'] is not None:
                        self.gamefile[i] = info['extra.gamefile']
                    # Update synchronizer for reset environment
                    if self.synchronizer is not None:
                        self.synchronizer.update_observation(i, text_obs[i])
                        self.synchronizer.update_completed(i, False)
                        self.synchronizer.clear_action_sequence(i)
        
        self.pre_text_obs = text_obs
        self.current_obs = text_obs
        
        if skip_reset:
            full_text_obs = self._build_text_obs_mixed(text_obs, self.envs.get_admissible_commands, infos)
        else:
            full_text_obs = self.build_text_obs(text_obs, self.envs.get_admissible_commands, init=True)
        
        print("[DEBUG] AlfWorldEnvironmentManager.reset(): Completed successfully")
        self.first_reset_done = True
        return {'text': full_text_obs, 'image': image_obs, 'anchor': text_obs}, infos
    
    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions, self.envs.get_admissible_commands)
        text_obs, image_obs, rewards, dones, infos = self.envs.step(actions)
        
        # Update action histories
        for i, action in enumerate(actions):
            self.current_action_histories[i].append(action)
        
        self.memory.store({'text_obs': self.pre_text_obs, 'action': actions})
        self.pre_text_obs = text_obs
        self.current_obs = text_obs

        # Record to synchronizer if enabled
        if self.synchronizer is not None:
            for i in range(len(actions)):
                self.synchronizer.record_action_simple(
                    env_id=i,
                    action=actions[i],
                    observation=text_obs[i],
                    step_idx=len(self.current_action_histories[i]) - 1,
                    training_step=self.current_training_step
                )
                self.synchronizer.update_observation(i, text_obs[i])
            
            for i, done in enumerate(dones):
                if done:
                    self.synchronizer.update_completed(i, True)

        full_text_obs = self.build_text_obs(text_obs, self.envs.get_admissible_commands)
        if 'extra.gamefile' not in infos[0] or infos[0]['extra.gamefile'] is None:
            infos = set_gamefile(infos, self.gamefile)

        # add action_valid to infos
        for i, info in enumerate(infos):
            info['is_action_valid'] = to_numpy(valids[i])
        
        # Mark completed environments for state diversity exclusion (both modes)
        for i, done in enumerate(dones):
            if done:
                self.completed_flags[i] = True
        
        # Clear memory and action history in persistence mode only
        # (in non-persistence mode, everything is reset on next reset() call anyway)
        if self.persistence_enabled:
            for i, done in enumerate(dones):
                if done:
                    self.memory.clear_single_env(i)
                    self.current_action_histories[i] = []

        next_observations = {'text': full_text_obs, 'image': image_obs, 'anchor': text_obs}
        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos

    def get_state_representations(self, mode="action_history"):
        """
        Get hashable state representations for non-completed environments.
        
        Args:
            mode: "action_history" (default) or "observation"
                - action_history: State is (gamefile, action_history_tuple)
                - observation: State is (gamefile, observation_text)
        
        Completed environments (done=True) are excluded from diversity calculation.
        
        Returns:
            List[Tuple]: One tuple per active environment
        """
        # Guard: Return empty if not initialized
        if not self.current_obs or not self.current_action_histories:
            return []
        
        states = []
        for i in range(len(self.current_obs)):
            # Skip completed environments
            if self.completed_flags and i < len(self.completed_flags) and self.completed_flags[i]:
                continue
            
            # Get task identifier
            if (hasattr(self, 'gamefile') and 
                self.gamefile and 
                i < len(self.gamefile) and 
                self.gamefile[i] is not None):
                task = self.gamefile[i]
            else:
                task = "task_{}".format(i)
            
            if mode == "observation":
                # Use observation text as state
                obs_text = self.current_obs[i] if i < len(self.current_obs) else ""
                states.append((task, obs_text))
            else:
                # Default: use action history as state
                action_history = tuple(self.current_action_histories[i])
                states.append((task, action_history))
        
        return states

    def get_episode_statistics(self, clear=True):
        """Get episode statistics from underlying environments (if supported)."""
        if hasattr(self.envs, 'get_episode_statistics'):
            return self.envs.get_episode_statistics(clear=clear)
        return None
    
    def reset_single_env(self, env_id: int, gamefile: str = None):
        """Reset a single environment (for synchronization)."""
        obs, info = self.envs.reset_single_env(env_id, gamefile=gamefile)
        
        self.current_obs[env_id] = obs
        self.current_action_histories[env_id] = []
        self.completed_flags[env_id] = False
        self.tasks[env_id] = self._extract_single_task(obs)
        self.pre_text_obs[env_id] = obs
        
        if 'extra.gamefile' in info:
            self.gamefile[env_id] = info['extra.gamefile']
        
        if self.synchronizer is not None:
            self.synchronizer.update_observation(env_id, obs)
            self.synchronizer.update_completed(env_id, False)
            self.synchronizer.clear_action_sequence(env_id)
        
        return obs, info
    
    def step_single_env_with_memory(self, env_id: int, action: str, record_to_synchronizer: bool = True):
        """Execute action on single env and record to memory."""
        obs, reward, done, info = self.envs.step_single_env(env_id, action)
        
        self.memory.store_single(env_id, {
            'text_obs': self.pre_text_obs[env_id],
            'action': action
        })
        
        self.pre_text_obs[env_id] = obs
        self.current_obs[env_id] = obs
        self.current_action_histories[env_id].append(action)
        
        if record_to_synchronizer and self.synchronizer is not None:
            self.synchronizer.record_action_simple(
                env_id=env_id,
                action=action,
                observation=obs,
                step_idx=len(self.current_action_histories[env_id]) - 1,
                training_step=self.current_training_step
            )
            self.synchronizer.update_observation(env_id, obs)
        
        if done:
            self.completed_flags[env_id] = True
            self.memory.clear_single_env(env_id)
            self.current_action_histories[env_id] = []
            if self.synchronizer is not None:
                self.synchronizer.update_completed(env_id, True)
        
        return obs, reward, done, info
    
    def replay_actions_on_env(self, env_id: int, action_sequence) -> str:
        """Replay action sequence on environment."""
        for record in action_sequence:
            obs, reward, done, info = self.step_single_env_with_memory(
                env_id=env_id,
                action=record.text_action,
                record_to_synchronizer=False
            )
            if done:
                break
        
        return self.current_obs[env_id]
    
    def copy_env_state(self, source_env_id: int, target_env_id: int):
        """Copy memory and state from source to target."""
        self.memory.copy_memory(source_env_id, target_env_id)
        self.current_action_histories[target_env_id] = list(self.current_action_histories[source_env_id])
        self.current_obs[target_env_id] = self.current_obs[source_env_id]
        self.pre_text_obs[target_env_id] = self.pre_text_obs[source_env_id]
        self.completed_flags[target_env_id] = self.completed_flags[source_env_id]
    
    def reset_envs_parallel(self, env_ids, gamefile=None):
        """
        Reset multiple environments to same gamefile in parallel.
        
        Used during sync - synchronizer state is updated separately in _synchronize_envs_parallel.
        
        Args:
            env_ids: List of environment indices to reset
            gamefile: Optional gamefile to load (same for all envs)
        """
        gamefiles = [gamefile] * len(env_ids) if gamefile else None
        results = self.envs.reset_envs_batch(env_ids, gamefiles)
        
        for env_id, (obs, info) in results.items():
            self.current_obs[env_id] = obs
            self.current_action_histories[env_id] = []
            self.completed_flags[env_id] = False
            self.tasks[env_id] = self._extract_single_task(obs)
            self.pre_text_obs[env_id] = obs
            
            if 'extra.gamefile' in info:
                self.gamefile[env_id] = info['extra.gamefile']
    
    def replay_actions_parallel(self, env_ids, action_sequence):
        """
        Replay action sequence on multiple environments in parallel.
        
        Each environment replays the same action sequence.
        Actions within each env are sequential, but across envs they are parallel.
        
        Args:
            env_ids: List of environment indices
            action_sequence: Action sequence to replay (list of ActionRecord objects)
        """
        active_env_ids = set(env_ids)
        
        for record in action_sequence:
            if not active_env_ids:
                break
            
            env_actions = {env_id: record.text_action for env_id in active_env_ids}
            
            results = self.envs.step_envs_batch(env_actions)
            
            newly_done = []
            for env_id, (obs, reward, done, info) in results.items():
                self.memory.store_single(env_id, {
                    'text_obs': self.pre_text_obs[env_id],
                    'action': record.text_action
                })
                self.pre_text_obs[env_id] = obs
                self.current_obs[env_id] = obs
                self.current_action_histories[env_id].append(record.text_action)
                
                if done:
                    self.completed_flags[env_id] = True
                    newly_done.append(env_id)
            
            for env_id in newly_done:
                active_env_ids.discard(env_id)
    
    def _extract_single_task(self, single_obs: str) -> str:
        task_start = single_obs.find('Your task is to: ')
        if task_start != -1:
            return single_obs[task_start + len('Your task is to: '):].strip()
        raise ValueError("Task description not found in text observation.")
    
    def _build_text_obs_mixed(self, text_obs: List[str], admissible_actions: List[List[str]], infos: List[dict]) -> List[str]:
        """
        Build text observations for mixed reset/skip scenario.
        did_reset=True: no history
        did_reset=False: include history
        """
        postprocess_text_obs = []
        memory_contexts = None
        valid_lens = None
        if self.config.env.history_length > 0:
            memory_contexts, valid_lens = self.memory.fetch(
                self.config.env.history_length,
                obs_key="text_obs",
                action_key="action")
        
        for i in range(len(text_obs)):
            reformatted_admissible_actions = "\n ".join(f"'{s}'" for s in admissible_actions[i] if s != 'help')
            did_reset = 'did_reset' in infos[i] and infos[i]['did_reset']
            
            if did_reset or self.config.env.history_length <= 0 or memory_contexts is None:
                obs = ALFWORLD_TEMPLATE_NO_HIS.format(
                    current_observation=text_obs[i],
                    admissible_actions=reformatted_admissible_actions
                )
            else:
                obs = ALFWORLD_TEMPLATE.format(
                    task_description=self.tasks[i],
                    step_count=len(self.memory[i]),
                    history_length=valid_lens[i],
                    action_history=memory_contexts[i],
                    current_step=len(self.memory[i]) + 1,
                    current_observation=text_obs[i],
                    admissible_actions=reformatted_admissible_actions
                )
            postprocess_text_obs.append(obs)
        return postprocess_text_obs
    
    def extract_task(self, text_obs: List[str]):
        for obs in text_obs:
            task_start = obs.find('Your task is to: ')
            
            if task_start != -1:
                self.tasks.append(obs[task_start + len('Your task is to: '):].strip())
            else:
                raise ValueError("Task description not found in text observation.")
        

    def build_text_obs(self, text_obs: List[str], admissible_actions: List[List[str]], init: bool = False) -> List[str]:
        """
        This function builds the text observation for the agent.
        """
        postprocess_text_obs = []
        if not init and self.config.env.history_length > 0:
            memory_contexts, valid_lens = self.memory.fetch(
                    self.config.env.history_length,
                    obs_key="text_obs",
                    action_key="action")
            
        for i in range(len(text_obs)):
            # exclude 'help' in admissible_actions[i]
            reformatted_admissible_actions = "\n ".join(f"'{s}'" for s in admissible_actions[i] if s != 'help')

            if init or self.config.env.history_length <= 0:
                obs = ALFWORLD_TEMPLATE_NO_HIS.format(
                    current_observation=text_obs[i],
                    admissible_actions=reformatted_admissible_actions
                )
            else:
                obs = ALFWORLD_TEMPLATE.format(
                    task_description=self.tasks[i],
                    step_count=len(self.memory[i]),
                    history_length=valid_lens[i],
                    action_history=memory_contexts[i],
                    current_step=len(self.memory[i]) + 1,
                    current_observation=text_obs[i],
                    admissible_actions=reformatted_admissible_actions
                )

            postprocess_text_obs.append(obs)
        return postprocess_text_obs

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        # Find the last entry with active masks
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info['won'])
                success['success_rate'].append(won_value)
                
                # Process game file if it exists
                gamefile = info.get("extra.gamefile")
                if gamefile:
                    self._process_gamefile(gamefile, won_value, success)
                return  # Exit after finding the first active mask

    def _process_gamefile(self, gamefile, won_value, success):
        tasks = [
            "pick_and_place",
            "pick_two_obj_and_place",
            "look_at_obj_in_light",
            "pick_heat_then_place_in_recep",
            "pick_cool_then_place_in_recep",
            "pick_clean_then_place_in_recep",
        ]
        
        for task in tasks:
            if task in gamefile:
                success[f"{task}_success_rate"].append(won_value)
                break


class SokobanEnvironmentManager(EnvironmentManagerBase):
    ACTION_LOOKUP = {
        0: "Still",
        1: "Up",
        2: "Down",
        3: "Left",
        4: "Right",
    }
    def __init__(self, envs, projection_f, config):
        self.is_multi_modal = envs.mode == 'rgb_array'
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)

    def reset(self, kwargs):
        obs, infos = self.envs.reset()
        if self.is_multi_modal:
            obs = np.array(obs, obs[0].dtype)
            self.pre_text_obs = self.envs.render(mode='tiny_rgb_array')
            observations = {
                'text': self.build_text_obs(infos, init=True), 
                'image': obs,   
                'anchor': obs
            }
        else:
            self.pre_text_obs = obs
            observations = {
                'text': self.build_text_obs(infos, obs, init=True),
                'image': None,
                'anchor': obs
            }
        self.memory.reset(batch_size = len(infos))
        return observations, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)

        next_obs, rewards, dones, infos = self.envs.step(actions)

        for i, info in enumerate(infos):
            info['is_action_valid'] = to_numpy(valids[i])

        self.memory.store({'text_obs': self.pre_text_obs, 'action': [self.ACTION_LOOKUP[act] for act in actions]})
        if self.is_multi_modal:
            next_obs = np.array(next_obs, next_obs[0].dtype)
            self.pre_text_obs = self.envs.render(mode='tiny_rgb_array')
            next_observations = {
                'text': self.build_text_obs(infos),  
                'image': next_obs,
                'anchor': next_obs 
            }
        else:
            self.pre_text_obs = next_obs
            next_observations = {
                'text': self.build_text_obs(infos, next_obs),  
                'image': None, 
                'anchor': next_obs 
            }

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos

    def build_text_obs(self, infos, text_obs: List[str]=None, init: bool = False) -> List[str]:
        """
        This function builds the text observation for the agent.
        """
        postprocess_text_obs = []

        if not init and self.config.env.history_length > 0:
            memory_contexts, valid_lens = self.memory.fetch(
                    self.config.env.history_length,
                    obs_key="text_obs",
                    action_key="action")
            
        for i in range(len(infos)):
            if init or self.config.env.history_length <= 0:
                obs = SOKOBAN_VISUAL_TEMPLATE if self.is_multi_modal \
                 else SOKOBAN_TEMPLATE_NO_HIS.format(
                    current_observation=text_obs[i],
                )
            else:
                if self.is_multi_modal:
                    obs = SOKOBAN_VISUAL_TEMPLATE
                else:
                    obs = SOKOBAN_TEMPLATE.format(
                        step_count=len(self.memory[i]),
                        history_length=valid_lens[i],
                        action_history=memory_contexts[i],
                        current_step=len(self.memory[i]) + 1,
                        current_observation=text_obs[i],
                    )
            postprocess_text_obs.append(obs)

        return postprocess_text_obs


class GymCardEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config):
        super().__init__(envs, projection_f, config)
    
    def reset(self, kwargs) -> Dict[str, Any]:
        obs, infos = self.envs.reset()
        # infos = [None] * self.envs.num_envs
        observations = {'text': self.build_text_obs(infos), 'image': obs, 'anchor': obs.copy()}
        
        return observations, infos

    def step(self, text_actions: List[str]):
        next_observations, rewards, dones, infos = super().step(text_actions)
        
        # add text observation to next_observations
        next_observations['text'] = self.build_text_obs(infos)
        next_observations['anchor'] = next_observations['image'].copy()

        return next_observations, rewards, dones, infos


    def build_text_obs(self, infos: Tuple[Dict]=None) -> List[str]:
        """
        This function builds the text observation for the agent.
        """
        postprocess_text_obs = []
        for i in range(len(infos)):
            if 'ezpoints' in self.config.env.env_name.lower():
                text_formula = ''.join(str(element) for element in infos[i]['Formula']) if infos[i] is not None else ''
                obs = GYM_CARDS_EZPOINTS_TEMPLATE.format(text_formula=text_formula)
            elif 'points24' in self.config.env.env_name.lower():
                text_formula = ''.join(str(element) for element in infos[i]['Formula']) if infos[i] is not None else ''
                obs = GYM_CARDS_POINTS24_TEMPLATE.format(text_formula=text_formula)
            elif 'numberline' in self.config.env.env_name.lower():
                obs = GYM_CARDS_NUMBERLINE_TEMPLATE
            elif "blackjack" in self.config.env.env_name.lower():
                obs = GYM_CARDS_BLACKJACK_TEMPLATE
            else:
                raise ValueError(f"Unsupported environment: {self.config.env.env_name}")
            postprocess_text_obs.append(obs)
        return postprocess_text_obs


class WebshopEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)
        
        # Persistence support
        self.persistence_enabled = self.config.env.get('enable_persistence', False)
        self.first_reset_done = False
    
    def reset(self, kwargs) -> Dict[str, Any]:
        # Determine if we should skip reset (persistence mode after first reset)
        skip_reset = self.persistence_enabled and self.first_reset_done
        
        obs, infos = self.envs.reset(skip_reset=skip_reset)
        
        if not skip_reset:
            # First reset: initialize everything
            self.tasks = self.extract_task(obs)
            self.memory.reset(batch_size=len(infos))
        else:
            # Persistence mode: some workers may have reset (completed), others skipped
            # Only update tasks for environments that actually reset
            # Note: Memory is NOT globally reset here - it persists across training steps
            # Individual env memory was already cleared in step() when done=True
            for i, info in enumerate(infos):
                if info['did_reset']:
                    # This environment was reset, extract its new task
                    self.tasks[i] = self._extract_single_task(obs[i])
                    # Also clear memory for this env (in case step() didn't run before done)
                    self.memory.clear_single_env(i)
        
        obs = self.format_obs(obs)
        
        # Format observations:
        # - For first reset (init=True): exclude history for all
        # - For skip_reset: use init based on individual did_reset status
        if skip_reset:
            # Mixed mode: each env may or may not have init=True
            observations = {
                'text': self._build_text_obs_mixed(obs, infos),
                'image': None,
                'anchor': obs.copy()
            }
        else:
            observations = {
                'text': self.build_text_obs(obs, infos, init=True), 
                'image': None, 
                'anchor': obs.copy()
            }
        self.pre_text_obs = obs
        
        # Mark that first reset is complete
        self.first_reset_done = True
        
        return observations, infos
    
    def _extract_single_task(self, single_obs: str) -> str:
        """Extract task from a single observation."""
        parts = single_obs.split(" [SEP] ")
        assert parts[1] == 'Instruction:'
        return parts[2]
    
    def _build_text_obs_mixed(self, text_obs: List[str], infos: List[dict]) -> List[str]:
        """Build text observations for mixed reset/skip scenario.
        
        For environments that reset (did_reset=True): use init=True (no history)
        For environments that skipped: use existing history
        """
        postprocess_text_obs = []
        
        # Prepare memory contexts for non-reset envs
        memory_contexts = None
        valid_lens = None
        if self.config.env.history_length > 0:
            memory_contexts, valid_lens = self.memory.fetch(
                self.config.env.history_length,
                obs_key="text_obs",
                action_key="action")
        
        for i in range(len(text_obs)):
            available_actions = self.format_avail_actions(infos[i]['available_actions'])
            reformatted_available_actions = "\n".join(f"'{s}'," for s in available_actions)
            
            did_reset = infos[i]['did_reset']
            
            if did_reset or self.config.env.history_length <= 0 or memory_contexts is None:
                # Use template without history (init mode)
                obs = WEBSHOP_TEMPLATE_NO_HIS.format(
                    task_description=self.tasks[i],
                    current_observation=text_obs[i],
                    available_actions=reformatted_available_actions
                )
            else:
                # Use template with history (continuation mode)
                obs = WEBSHOP_TEMPLATE.format(
                    task_description=self.tasks[i],
                    step_count=len(self.memory[i]),
                    history_length=valid_lens[i],
                    action_history=memory_contexts[i],
                    current_step=len(self.memory[i]) + 1,
                    current_observation=text_obs[i],
                    available_actions=reformatted_available_actions
                )
                if len(obs) > 13000:
                    print(f"Warning len(obs)={len(obs)} is too long")
                    obs = WEBSHOP_TEMPLATE_NO_HIS.format(
                        task_description=self.tasks[i],
                        current_observation=text_obs[i],
                        available_actions=reformatted_available_actions
                    )
            
            postprocess_text_obs.append(obs)
        
        return postprocess_text_obs

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)
        next_obs, rewards, dones, infos = self.envs.step(actions)

        next_obs = self.format_obs(next_obs)

        self.memory.store({'text_obs': self.pre_text_obs, 'action': actions})
        self.pre_text_obs = next_obs

        next_observations = {
            'text': self.build_text_obs(next_obs, infos),
            'image': None,
            'anchor': next_obs.copy()
        }
        # add action_valid to infos
        for i, info in enumerate(infos):
            info['is_action_valid'] = to_numpy(valids[i])
        
        # Clear memory for completed environments (persistence mode)
        # When done=True, the environment will reset on next training step
        # Memory is cleared since the goal will change
        if self.persistence_enabled:
            for i, done in enumerate(dones):
                if done:
                    self.memory.clear_single_env(i)

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos
    
    def get_episode_statistics(self, clear=True):
        """Get episode statistics from underlying environments.
        
        For backward compatibility, returns None if method doesn't exist.
        """
        if hasattr(self.envs, 'get_episode_statistics'):
            return self.envs.get_episode_statistics(clear=clear)
        return None

    def extract_task(self, text_obs: List[str]):
        tasks = []
        for obs in text_obs:
            parts = obs.split(" [SEP] ")
            assert parts[1]=='Instruction:'
            tasks.append(parts[2])
        return tasks
    
    def format_obs(self, text_obs):
        postprocess_text_obs = []
        for i in range(len(text_obs)):
            parts = text_obs[i].split(" [SEP] ")
            # the index of self.tasks[i] in parts
            try:
                index = parts.index(self.tasks[i])
                reformatted_obs = " [SEP] ".join(f"'{p}'" for p in parts[index+1:])
            except:
                reformatted_obs = text_obs[i]

            postprocess_text_obs.append(reformatted_obs)

        return postprocess_text_obs
    
    def format_avail_actions(self, avail):
        actions = []

        for key in avail.keys():
            if key not in ["has_search_bar", "clickables"]:
                raise ValueError(f"Unknown key in available actions: {key}")

        if avail["has_search_bar"]:
            actions.append("search[<your query>]")

        for txt in avail["clickables"]:
            actions.append(f"click[{txt}]")

        return actions
            
    def build_text_obs(self, text_obs: List[str], infos: List[List[str]], init: bool = False) -> List[str]:
        """
        This function builds the text observation for the agent.
        """
        postprocess_text_obs = []
        if not init and self.config.env.history_length > 0:
            memory_contexts, valid_lens = self.memory.fetch(
                    self.config.env.history_length,
                    obs_key="text_obs",
                    action_key="action")
            
        for i in range(len(text_obs)):
            
            available_actions = self.format_avail_actions(infos[i]['available_actions'])
            reformatted_available_actions = "\n".join(f"'{s}'," for s in available_actions)

            if init or self.config.env.history_length <= 0:
                obs = WEBSHOP_TEMPLATE_NO_HIS.format(
                    task_description=self.tasks[i],
                    current_observation=text_obs[i],
                    available_actions=reformatted_available_actions
                )
            else:
                obs = WEBSHOP_TEMPLATE.format(
                    task_description=self.tasks[i],
                    step_count=len(self.memory[i]),
                    history_length=valid_lens[i],
                    action_history=memory_contexts[i],
                    current_step=len(self.memory[i]) + 1,
                    current_observation=text_obs[i],
                    available_actions=reformatted_available_actions
                )
                if len(obs) > 13000:
                    print(f"Warning len(obs)={len(obs)} is too long")
                    obs = WEBSHOP_TEMPLATE_NO_HIS.format(
                        task_description=self.tasks[i],
                        current_observation=text_obs[i],
                        available_actions=reformatted_available_actions
                    )

            postprocess_text_obs.append(obs)

        return postprocess_text_obs

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info['won'])
                score_value = float(info['task_score'])
                success['success_rate'].append(won_value)
                success['webshop_task_score (not success_rate)'].append(score_value)
                # final_score_this_traj: use won_value (0 or 1) since webshop wrapper reward is binary (10 for win, 0 otherwise)
                success['final_score_this_traj'].append(won_value)
                return

class AppWorldEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)
    
    def reset(self, kwargs):
        text_obs, infos = self.envs.reset()
        
        self.supervisors = [info['supervisor'] for info in infos]
        self.memory.reset(batch_size = len(text_obs))
        self.tasks = text_obs.copy()
        self.pre_text_obs = text_obs

        full_text_obs = self.build_text_obs(text_obs, init=True)
        return {'text': full_text_obs, 'image': None, 'anchor': text_obs}, infos
    
    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)

        text_obs, rewards, dones, infos = self.envs.step(actions)

        self.memory.store({'text_obs': text_obs, 'action': actions})
        self.pre_text_obs = text_obs

        full_text_obs = self.build_text_obs(text_obs)

        # add action_valid to infos
        for i, info in enumerate(infos):
            info['is_action_valid'] = to_numpy(valids[i])

        next_observations = {'text': full_text_obs, 'image': None, 'anchor': text_obs}
        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos
    

    def build_text_obs(self, text_obs: List[str], init: bool = False) -> List[str]:
        """
        This function builds the text observation for the agent.
        """
        postprocess_text_obs = []
        if init and self.supervisors is not None:
            for i in range(len(text_obs)):
                obs = APPWORLD_TEMPLATE_NO_HIS.format(
                        supervisor_first_name=self.supervisors[i]['first_name'],
                        supervisor_last_name=self.supervisors[i]['last_name'],
                        supervisor_email=self.supervisors[i]['email'],
                        supervisor_phone_number=self.supervisors[i]['phone_number'],
                        task_description=self.tasks[i],
                    )
                postprocess_text_obs.append(obs)
        else:
            for i in range(len(text_obs)):
                # Get last `history_length` steps
                recent_history = self.memory[i][-self.config.env.history_length:]
                valid_history_length = len(recent_history)
                start_index = len(self.memory[i]) - valid_history_length
                action_history = ""
                for j, record in enumerate(recent_history):
                    step_number = start_index + j + 1
                    action = record["action"]
                    env_obs = record["text_obs"]
                    action_history += f"\nCode {step_number}: \n{action}\n\nResult {step_number}: \n{env_obs}\n"
                
                if len(action_history) > 10000:
                    action_history = "... " + action_history[-10000:]

                obs = APPWORLD_TEMPLATE.format(
                        supervisor_first_name=self.supervisors[i]['first_name'],
                        supervisor_last_name=self.supervisors[i]['last_name'],
                        supervisor_email=self.supervisors[i]['email'],
                        supervisor_phone_number=self.supervisors[i]['phone_number'],
                        task_description=self.tasks[i],
                        step_count=len(self.memory[i]),
                        history_length=valid_history_length,
                        action_history=action_history.strip(),
                        current_step=len(self.memory[i]) + 1,
                        current_observation=text_obs[i],
                    )
                postprocess_text_obs.append(obs)
        return postprocess_text_obs

def make_envs(config):
    """
    Create enviroments 
    """ 
    # check if config.env.rollout.n is an integer
    if not isinstance(config.env.rollout.n, int):
        raise ValueError("config.env.rollout.n should be an integer")
    group_n = config.env.rollout.n if config.env.rollout.n > 0 else 1
    resources_per_worker = OmegaConf.to_container(config.env.resources_per_worker, resolve=True)

    if "search" in config.env.env_name.lower():
        from agent_system.environments.env_package.search import build_search_envs, search_projection
        _envs = build_search_envs(seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n, is_train=True, env_config=config.env)
        _val_envs = build_search_envs(seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1, is_train=False, env_config=config.env)

        projection_f = partial(search_projection)
        envs = SearchEnvironmentManager(_envs, projection_f, config)
        val_envs = SearchEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs
    elif "gym_cards" in config.env.env_name.lower():
        from agent_system.environments.env_package.gym_cards import build_gymcards_envs, gym_projection
        _envs = build_gymcards_envs(env_name=config.env.env_name, seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n, is_train=True, resources_per_worker=resources_per_worker)
        _val_envs = build_gymcards_envs(env_name=config.env.env_name, seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1, is_train=False, resources_per_worker=resources_per_worker)
        
        projection_f = partial(gym_projection, env_name=config.env.env_name)
        envs = GymCardEnvironmentManager(_envs, projection_f, config)
        val_envs = GymCardEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs
    elif "alfworld" in config.env.env_name.lower():
        from agent_system.environments.env_package.alfworld import build_alfworld_envs, alfworld_projection
        if config.env.env_name == 'alfworld/AlfredThorEnv':
            alf_config_path = os.path.join(os.path.dirname(__file__), 'env_package/alfworld/configs/config_tw.yaml')
        elif config.env.env_name == 'alfworld/AlfredTWEnv':
            alf_config_path = os.path.join(os.path.dirname(__file__), 'env_package/alfworld/configs/config_tw.yaml')
        else:
            raise ValueError(f"Unsupported environment: {config.env.env_name}")

        env_kwargs = {
            'eval_dataset': 'eval_in_distribution', # 'eval_in_distribution' or 'eval_out_of_distribution'
        }
        # Add persistence support for training environments
        if config.env.get('enable_persistence', False):
            env_kwargs['persistence_enabled'] = True
            env_kwargs['max_steps_per_env'] = config.env.max_steps_per_env
            # Optional forced reset penalty
            if config.env.get('enable_forced_reset_penalty', False):
                env_kwargs['enable_forced_reset_penalty'] = True
                env_kwargs['forced_reset_penalty_value'] = config.env.get('forced_reset_penalty_value', -1.0)
        
        _envs = build_alfworld_envs(alf_config_path, config.env.seed, config.data.train_batch_size, group_n, is_train=True, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        
        # Validation environments should NOT use persistence
        val_env_kwargs = {
            'eval_dataset': 'eval_in_distribution',
            'persistence_enabled': False,
        }
        _val_envs = build_alfworld_envs(alf_config_path, config.env.seed + 1000, config.data.val_batch_size, 1, is_train=False, env_kwargs=val_env_kwargs, resources_per_worker=resources_per_worker)
        
        projection_f = partial(alfworld_projection)
        envs = AlfWorldEnvironmentManager(_envs, projection_f, config)
        val_envs = AlfWorldEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs
    elif "sokoban" in config.env.env_name.lower():
        from agent_system.environments.env_package.sokoban import build_sokoban_envs, sokoban_projection
        env_kwargs = {
            'dim_room': config.env.sokoban.dim_room,
            'num_boxes': config.env.sokoban.num_boxes,
            'max_steps': config.env.max_steps,
            'search_depth': config.env.sokoban.search_depth
        }
        _envs = build_sokoban_envs(config.env.seed, config.data.train_batch_size, group_n, mode=config.env.sokoban.mode, is_train=True, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        _val_envs = build_sokoban_envs(config.env.seed + 1000, config.data.val_batch_size, 1, mode=config.env.sokoban.mode, is_train=False, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        
        projection_f = partial(sokoban_projection)
        envs = SokobanEnvironmentManager(_envs, projection_f, config)
        val_envs = SokobanEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs
    elif "arc" in config.env.env_name.lower() or "arcagi" in config.env.env_name.lower():
        from agent_system.environments.env_package.arcagi import build_arc_envs, arc_agi_projection
        # Get mode separately since it's passed as positional argument
        arc_mode = config.env.arc_mode if 'arc_mode' in config.env else 'both'
        arc_text_only = bool(getattr(config.env, 'arc_text_only', False))
        game_id = config.env.game_id if 'game_id' in config.env else 'lp85-d265526edbaa'
        
        # Build env_kwargs with required fields
        env_kwargs = {'game_id': game_id}
        
        # Add optional imitation learning parameters if present
        if 'imitation_jsonl' in config.env:
            env_kwargs['imitation_jsonl'] = config.env.imitation_jsonl
            env_kwargs['imitation_reward'] = config.env.imitation_reward if 'imitation_reward' in config.env else 0.5
        
        # Add persistence support if enabled (training only)
        if 'enable_persistence' in config.env:
            env_kwargs['persistence_enabled'] = config.env.enable_persistence
        
        # Add no passing penalty support if enabled (renamed from no_progress_penalty)
        if 'enable_no_passing_penalty' in config.env:
            env_kwargs['enable_no_passing_penalty'] = config.env.enable_no_passing_penalty
            if 'no_passing_penalty_value' in config.env:
                env_kwargs['no_passing_penalty_value'] = config.env.no_passing_penalty_value
        
        # Add no change penalty support if enabled
        if 'enable_no_change_penalty' in config.env:
            env_kwargs['enable_no_change_penalty'] = config.env.enable_no_change_penalty
            if 'no_change_penalty_value' in config.env:
                env_kwargs['no_change_penalty_value'] = config.env.no_change_penalty_value
        if arc_text_only:
            arc_mode = 'grid'
        
        # Build training environments with persistence support
        _envs = build_arc_envs(
            seed=config.env.seed,
            env_num=config.data.train_batch_size,
            group_n=group_n,
            mode=arc_mode,
            is_train=True,
            env_kwargs=env_kwargs,
            resources_per_worker=resources_per_worker
        )
        
        # Build validation environments WITHOUT persistence (always reset for consistency)
        val_env_kwargs = env_kwargs.copy()
        val_env_kwargs['persistence_enabled'] = False  # Validation always resets
        _val_envs = build_arc_envs(
            seed=config.env.seed + 1000,
            env_num=config.data.val_batch_size,
            group_n=1,
            mode=arc_mode,
            is_train=False,
            env_kwargs=val_env_kwargs,
            resources_per_worker=resources_per_worker
        )
        
        projection_f = partial(arc_agi_projection)
        envs = ARCEnvironmentManager(_envs, projection_f, config)
        val_envs = ARCEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs
    elif "webshop" in config.env.env_name.lower():
        from agent_system.environments.env_package.webshop import build_webshop_envs, webshop_projection
        if config.env.webshop.use_small:
            file_path = os.path.join(os.path.dirname(__file__), 'env_package/webshop/webshop/data/items_shuffle_1000.json')
            attr_path = os.path.join(os.path.dirname(__file__), 'env_package/webshop/webshop/data/items_ins_v2_1000.json')
        else:
            file_path = os.path.join(os.path.dirname(__file__), 'env_package/webshop/webshop/data/items_shuffle.json')
            attr_path = os.path.join(os.path.dirname(__file__), 'env_package/webshop/webshop/data/items_ins_v2.json')
        env_kwargs = {
                    'observation_mode': 'text', 
                    'num_products': None, 
                    'human_goals': config.env.webshop.human_goals,
                    'file_path': file_path,
                    'attr_path': attr_path
                    }
        
        # Add persistence support for training environments
        if config.env.get('enable_persistence', False):
            env_kwargs['persistence_enabled'] = True
            env_kwargs['max_steps_per_env'] = config.env.max_steps_per_env
            # Optional forced reset penalty
            if config.env.get('enable_forced_reset_penalty', False):
                env_kwargs['enable_forced_reset_penalty'] = True
                env_kwargs['forced_reset_penalty_value'] = config.env.get('forced_reset_penalty_value', -1.0)
        
        _envs = build_webshop_envs(seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n, is_train=True, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        
        # Validation environments should NOT use persistence (always reset for consistency)
        val_env_kwargs = {
            'observation_mode': 'text',
            'num_products': None,
            'human_goals': config.env.webshop.human_goals,
            'file_path': file_path,
            'attr_path': attr_path,
            'persistence_enabled': False,
        }
        _val_envs = build_webshop_envs(seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1, is_train=False, env_kwargs=val_env_kwargs, resources_per_worker=resources_per_worker)

        projection_f = partial(webshop_projection)
        envs = WebshopEnvironmentManager(_envs, projection_f, config)
        val_envs = WebshopEnvironmentManager(_val_envs, projection_f, config)
        import time
        time.sleep((config.data.train_batch_size * group_n + config.data.val_batch_size) * 0.1) # wait for the envs to be ready
        return envs, val_envs
    elif "appworld" in config.env.env_name.lower():
        from agent_system.environments.env_package.appworld import build_appworld_envs, appworld_projection
        _envs = build_appworld_envs(dataset_name='train', seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n, start_server_id=0, resources_per_worker=resources_per_worker)
        _val_envs = build_appworld_envs(dataset_name='test_normal', seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1, start_server_id=config.data.train_batch_size*group_n, resources_per_worker=resources_per_worker)
        
        projection_f = partial(appworld_projection)
        envs = AppWorldEnvironmentManager(_envs, projection_f, config)
        val_envs = AppWorldEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs
    else:
        print("Environment not supported")
        exit(1)