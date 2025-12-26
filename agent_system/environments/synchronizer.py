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

import time
import random
import logging
import copy
import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any

logger = logging.getLogger(__name__)


@dataclass
class ActionRecord:
    """Single action executed by an environment."""
    text_action: str
    action_id: int
    action_data: Dict
    score_before: int
    score_after: int
    state_after: str
    step_idx: int
    training_step: int
    timestamp: float = field(default_factory=time.time)


@dataclass
class SyncRecord:
    """Record of a synchronization event."""
    training_step: int
    target_env_id: int
    source_env_id: int
    score_before: int
    score_after: int
    expected_score: int
    expected_state: str
    success: bool
    replay_steps: int
    timestamp: float = field(default_factory=time.time)


class EnvironmentSynchronizerBase(ABC):
    """
    Abstract base class for environment synchronization.
    
    Provides shared infrastructure for tracking action sequences and 
    executing synchronization. Subclasses implement environment-specific
    sync policies.
    """
    
    def __init__(self, num_envs: int, config, group_size: int = 1):
        """
        Initialize synchronizer base.
        
        Args:
            num_envs: Number of parallel environments
            config: Configuration with sync parameters
            group_size: Number of environments per group (for group-level sync)
        """
        self.num_envs = num_envs
        self.config = config
        self.group_size = group_size
        self.num_groups = num_envs // group_size if group_size > 1 else 1
        
        # Shared: Track action sequences per environment
        self._action_sequences = {i: [] for i in range(num_envs)}
        
        # Shared: Track sync history
        self._sync_history = []
    
    def get_action_sequence(self, env_id: int) -> List[ActionRecord]:
        """Get full action sequence for an environment."""
        return self._action_sequences[env_id]
    
    def clear_action_sequence(self, env_id: int):
        """Clear action sequence for an environment (on reset)."""
        self._action_sequences[env_id] = []
    
    def record_action_simple(
        self,
        env_id: int,
        action: str,
        observation: str,
        step_idx: int,
        training_step: int
    ):
        """Record an action (simplified version without scores)."""
        action_record = ActionRecord(
            text_action=action,
            action_id=-1,
            action_data={},
            score_before=0,
            score_after=0,
            state_after=observation,
            step_idx=step_idx,
            training_step=training_step
        )
        self._action_sequences[env_id].append(action_record)
    
    @abstractmethod
    def evaluate_sync_policy(self, **kwargs) -> Dict[int, int]:
        """
        Determine which environments should be synchronized.
        
        Returns:
            Dict mapping {target_env_id: source_env_id}
        """
        pass
    
    @abstractmethod
    def _synchronize_single_env(
        self,
        target_env_id: int,
        source_env_id: int,
        env_manager,
        training_step: int
    ):
        """Synchronize a single environment to match source."""
        pass
    
    def execute_sync(
        self,
        sync_mapping: Dict[int, int],
        env_manager,
        training_step: int
    ):
        """
        Execute synchronization for all mapped environments.
        
        Args:
            sync_mapping: Dict mapping {target_env_id: source_env_id}
            env_manager: Environment manager instance
            training_step: Current training step
        """
        start_time = time.time()
        
        logger.info(f"Starting synchronization of {len(sync_mapping)} environments")
        logger.warning(
            f"[SYNC_EXECUTE] Begin sync at training_step={training_step}, "
            f"mapping={sync_mapping}"
        )
        
        for i, (target_id, source_id) in enumerate(sync_mapping.items()):
            env_start_time = time.time()
            logger.info(f"[{i+1}/{len(sync_mapping)}] Syncing env {target_id} to env {source_id}")
            
            self._synchronize_single_env(
                target_env_id=target_id,
                source_env_id=source_id,
                env_manager=env_manager,
                training_step=training_step
            )
            
            env_elapsed = time.time() - env_start_time
            logger.info(f"[{i+1}/{len(sync_mapping)}] Completed sync for env {target_id} in {env_elapsed:.1f}s")
        
        total_time = time.time() - start_time
        logger.info(f"Synchronization complete: {len(sync_mapping)} environments in {total_time:.1f}s")
        logger.warning(
            f"[SYNC_EXECUTE] Completed sync batch size={len(sync_mapping)}, "
            f"duration={total_time:.2f}s"
        )
    
    def _verify_action_sequences_match(self, source_env_id: int, target_env_id: int):
        """Verify action sequences are identical after sync."""
        source_sequence = self._action_sequences[source_env_id]
        target_sequence = self._action_sequences[target_env_id]
        
        if len(target_sequence) != len(source_sequence):
            raise AssertionError(
                f"Action sequence length mismatch after sync: "
                f"source={len(source_sequence)}, target={len(target_sequence)}"
            )
        
        for i, (src_action, tgt_action) in enumerate(zip(source_sequence, target_sequence)):
            if (src_action.text_action != tgt_action.text_action or 
                src_action.step_idx != tgt_action.step_idx):
                raise AssertionError(
                    f"Action mismatch at index {i}: "
                    f"source=({src_action.text_action}, idx={src_action.step_idx}), "
                    f"target=({tgt_action.text_action}, idx={tgt_action.step_idx})"
                )


class ARCSynchronizer(EnvironmentSynchronizerBase):
    """
    ARC-AGI synchronization: Score-based global synchronization.
    
    Syncs underperforming environments (by score gap) to high-performing ones.
    """
    
    def __init__(self, num_envs: int, config):
        super().__init__(num_envs, config, group_size=1)
        
        # ARC-specific: Track scores and states
        self._current_scores = {i: 0 for i in range(num_envs)}
        self._current_states = {i: "NOT_PLAYED" for i in range(num_envs)}
    
    def record_action(
        self,
        env_id: int,
        text_action: str,
        action_id: int,
        action_data: Dict,
        score_before: int,
        score_after: int,
        state_after: str,
        training_step: int,
        step_idx: int
    ):
        """Record an action with full score information."""
        action_record = ActionRecord(
            text_action=text_action,
            action_id=action_id,
            action_data=action_data,
            score_before=score_before,
            score_after=score_after,
            state_after=state_after,
            step_idx=step_idx,
            training_step=training_step
        )
        self._action_sequences[env_id].append(action_record)
    
    def update_score(self, env_id: int, score: int, state: str):
        """Update current score and state for an environment."""
        self._current_scores[env_id] = score
        self._current_states[env_id] = state
    
    def get_score(self, env_id: int) -> int:
        """Get current score for an environment."""
        return self._current_scores[env_id]
    
    def get_state(self, env_id: int) -> str:
        """Get current state for an environment."""
        return self._current_states[env_id]
    
    def evaluate_sync_policy(
        self,
        sync_score_gap: int = 2,
        sync_strategy: str = 'random'
    ) -> Dict[int, int]:
        """
        ARC sync policy: Score-based global synchronization.
        
        Args:
            sync_score_gap: Score difference threshold for triggering sync
            sync_strategy: 'random', 'best_only', or 'round_robin'
        
        Returns:
            Dict mapping {target_env_id: source_env_id}
        """
        scores = {env_id: self._current_scores[env_id] for env_id in range(self.num_envs)}
        
        if len(scores) == 0:
            return {}
        
        max_score = max(scores.values())
        high_performers = [env_id for env_id, score in scores.items() if score == max_score]
        underperformers = [
            env_id for env_id, score in scores.items() 
            if (max_score - score) >= sync_score_gap
        ]
        
        if len(underperformers) == 0 or len(high_performers) == 0:
            logger.warning(
                f"[SYNC_POLICY] Skipping sync: scores={scores}, "
                f"max_score={max_score}, high_performers={high_performers}, "
                f"underperformers={underperformers}, gap={sync_score_gap}"
            )
            return {}
        
        logger.warning(
            f"[SYNC_POLICY] ARC sync: scores={scores}, "
            f"high_performers={high_performers}, "
            f"underperformers={underperformers}, strategy={sync_strategy}"
        )
        
        sync_mapping = {}
        if sync_strategy == 'random':
            for target_id in underperformers:
                source_id = random.choice(high_performers)
                sync_mapping[target_id] = source_id
        elif sync_strategy == 'best_only':
            best_id = high_performers[0]
            for target_id in underperformers:
                sync_mapping[target_id] = best_id
        elif sync_strategy == 'round_robin':
            for i, target_id in enumerate(underperformers):
                source_id = high_performers[i % len(high_performers)]
                sync_mapping[target_id] = source_id
        else:
            raise ValueError(f"Unknown sync_strategy: {sync_strategy}")
        
        logger.warning(f"[SYNC_POLICY] Sync mapping selected: {sync_mapping}")
        return sync_mapping
    
    def _synchronize_single_env(
        self,
        target_env_id: int,
        source_env_id: int,
        env_manager,
        training_step: int
    ):
        """ARC-specific synchronization with score/state verification."""
        source_sequence = copy.deepcopy(self._action_sequences[source_env_id])
        expected_score = self._current_scores[source_env_id]
        expected_state = self._current_states[source_env_id]
        source_memory_length = env_manager.memory.get_memory_length(source_env_id)
        
        if len(source_sequence) == 0:
            raise ValueError(
                f"Source environment {source_env_id} has empty action sequence. "
                f"Cannot sync to empty sequence."
            )
        
        score_before_sync = self._current_scores[target_env_id]
        
        logger.info(
            f"Source env {source_env_id} state before sync: "
            f"actions={len(source_sequence)}, score={expected_score}, state={expected_state}, "
            f"memory_length={source_memory_length}"
        )
        logger.warning(
            f"[SYNC_SINGLE] ARC target={target_env_id}, source={source_env_id}, "
            f"expected_score={expected_score}, expected_state={expected_state}, "
            f"source_actions={len(source_sequence)}"
        )
        
        # Reset and replay
        env_manager.reset_single_env(target_env_id)
        env_manager.memory.clear_single_env(target_env_id)
        
        final_score, final_state = env_manager.replay_actions_on_env(
            target_env_id, source_sequence
        )
        
        assert final_score == expected_score, (
            f"API sync failed for env {target_env_id}: "
            f"expected score {expected_score}, got {final_score}"
        )
        assert final_state == expected_state, (
            f"API sync failed for env {target_env_id}: "
            f"expected state {expected_state}, got {final_state}"
        )
        
        # Copy memory from source
        env_manager.memory.clear_single_env(target_env_id)
        env_manager.copy_env_state(source_env_id, target_env_id)
        
        # Verify memory
        memory_identical = env_manager.memory.verify_memory_identical(source_env_id, target_env_id)
        assert memory_identical, (
            f"Memory verification failed: "
            f"env {target_env_id} memory is not identical to env {source_env_id}"
        )
        
        target_memory_length = env_manager.memory.get_memory_length(target_env_id)
        assert target_memory_length == source_memory_length, (
            f"Memory length mismatch: source={source_memory_length}, target={target_memory_length}"
        )
        
        # Verify env_manager state
        target_current_state = env_manager.current_states[target_env_id]
        source_current_state = env_manager.current_states[source_env_id]
        assert target_current_state == source_current_state, (
            f"current_states mismatch: target={target_current_state}, source={source_current_state}"
        )
        
        if env_manager.previous_info_list and len(env_manager.previous_info_list) > target_env_id:
            target_info = env_manager.previous_info_list[target_env_id]
            source_info = env_manager.previous_info_list[source_env_id]
            assert target_info['score'] == source_info['score'], (
                f"previous_info_list score mismatch: target={target_info['score']}, source={source_info['score']}"
            )
            assert target_info['state'] == source_info['state'], (
                f"previous_info_list state mismatch: target={target_info['state']}, source={source_info['state']}"
            )
        
        logger.info(
            f"Sync successful: env {target_env_id} reached same state as env {source_env_id} - "
            f"score={final_score}, state={final_state}, actions_replayed={len(source_sequence)}"
        )
        
        # Update synchronizer state
        self._current_scores[target_env_id] = final_score
        self._current_states[target_env_id] = final_state
        self._action_sequences[target_env_id] = copy.deepcopy(source_sequence)
        
        # Verify action sequences
        self._verify_action_sequences_match(source_env_id, target_env_id)
        
        # Record sync
        sync_record = SyncRecord(
            training_step=training_step,
            target_env_id=target_env_id,
            source_env_id=source_env_id,
            score_before=score_before_sync,
            score_after=final_score,
            expected_score=expected_score,
            expected_state=expected_state,
            success=True,
            replay_steps=len(source_sequence)
        )
        self._sync_history.append(sync_record)
        
        logger.warning(
            f"[SYNC_SINGLE] Completed sync target_env={target_env_id} "
            f"from source_env={source_env_id}, final_score={final_score}, "
            f"actions_replayed={len(source_sequence)}, "
            f"target_memory_length={target_memory_length}"
        )


class ALFWorldSynchronizer(EnvironmentSynchronizerBase):
    """
    ALFWorld synchronization: Observation-based group-level synchronization.
    
    Syncs environments within the same task group to align their states.
    """
    
    def __init__(self, num_envs: int, config, group_size: int):
        super().__init__(num_envs, config, group_size)
        
        # ALFWorld-specific: Track observations and completion
        self._current_observations = {i: "" for i in range(num_envs)}
        self._completed_flags = {i: False for i in range(num_envs)}
    
    def update_observation(self, env_id: int, observation: str):
        """Update current observation for an environment."""
        self._current_observations[env_id] = observation
    
    def update_completed(self, env_id: int, completed: bool):
        """Mark environment as completed or active."""
        self._completed_flags[env_id] = completed
    
    def evaluate_sync_policy(
        self,
        sync_strategy: str = 'random'
    ) -> Dict[int, int]:
        """
        ALFWorld sync policy: Observation-based group-level synchronization.
        
        Args:
            sync_strategy: 'random' or 'major' (majority observation)
        
        Returns:
            Dict mapping {target_env_id: source_env_id}
        """
        from collections import Counter
        
        sync_mapping = {}
        
        for group_idx in range(self.num_groups):
            group_start = group_idx * self.group_size
            group_envs = list(range(group_start, group_start + self.group_size))
            
            # CRITICAL: Skip ENTIRE group if ANY environment is completed.
            # Reason: When any env completes, the next reset() will reset ALL envs
            # in the group (GRPO requirement). Any sync work done here would be
            # immediately undone by that group reset.
            completed_in_group = [eid for eid in group_envs if self._completed_flags[eid]]
            if completed_in_group:
                logger.warning(
                    f"[SYNC_POLICY] Skipping group {group_idx}: envs {completed_in_group} "
                    f"completed - group will reset next step"
                )
                continue
            
            # All envs in group are active (no completions)
            active_envs = group_envs
            
            if len(active_envs) <= 1:
                continue
            
            # Safety check: Skip groups where any env has empty action sequence
            # This indicates the group just reset (all envs reset together for GRPO)
            # and sync is not needed since all envs already have same state
            envs_with_empty_actions = [eid for eid in active_envs if len(self._action_sequences[eid]) == 0]
            if envs_with_empty_actions:
                logger.warning(
                    f"[SYNC_POLICY] Skipping group {group_idx}: envs {envs_with_empty_actions} "
                    f"have empty action sequences (just reset)"
                )
                continue
            
            group_obs = {env_id: self._current_observations[env_id] for env_id in active_envs}
            
            if sync_strategy == 'random':
                source_id = random.choice(active_envs)
            elif sync_strategy == 'major':
                obs_counts = Counter(group_obs.values())
                majority_obs, _ = obs_counts.most_common(1)[0]
                source_candidates = [eid for eid, obs in group_obs.items() if obs == majority_obs]
                # Pick randomly among candidates with the same (most common) observation
                # to avoid deterministic bias when there are ties
                source_id = random.choice(source_candidates)
            else:
                raise ValueError(f"Unknown sync_strategy for ALFWorld: '{sync_strategy}'")
            
            for target_id in active_envs:
                if target_id != source_id:
                    sync_mapping[target_id] = source_id
        
        if sync_mapping:
            logger.warning(
                f"[SYNC_POLICY] ALFWorld group sync: {len(sync_mapping)} envs to sync, "
                f"strategy={sync_strategy}"
            )
        
        return sync_mapping
    
    def _synchronize_single_env(
        self,
        target_env_id: int,
        source_env_id: int,
        env_manager,
        training_step: int
    ):
        """ALFWorld-specific synchronization with gamefile reset."""
        source_sequence = copy.deepcopy(self._action_sequences[source_env_id])
        expected_gamefile = env_manager.gamefile[source_env_id]
        
        logger.warning(
            f"[SYNC_SINGLE] ALFWorld target={target_env_id}, source={source_env_id}, "
            f"gamefile={expected_gamefile}, actions={len(source_sequence)}"
        )
        
        # Reset with specific gamefile
        env_manager.reset_single_env(target_env_id, gamefile=expected_gamefile)
        env_manager.memory.clear_single_env(target_env_id)
        
        # Replay actions if any
        if len(source_sequence) > 0:
            env_manager.replay_actions_on_env(target_env_id, source_sequence)
        
        # Copy memory from source
        env_manager.memory.clear_single_env(target_env_id)
        env_manager.copy_env_state(source_env_id, target_env_id)
        
        # Verify memory
        memory_identical = env_manager.memory.verify_memory_identical(source_env_id, target_env_id)
        assert memory_identical, (
            f"Memory verification failed: "
            f"env {target_env_id} memory is not identical to env {source_env_id}"
        )
        
        # Update synchronizer state
        self._current_observations[target_env_id] = self._current_observations[source_env_id]
        self._completed_flags[target_env_id] = False
        self._action_sequences[target_env_id] = copy.deepcopy(source_sequence)
        
        # Verify action sequences
        if len(source_sequence) > 0:
            self._verify_action_sequences_match(source_env_id, target_env_id)
        
        logger.warning(
            f"[SYNC_SINGLE] ALFWorld completed sync target={target_env_id} "
            f"from source={source_env_id}, actions_replayed={len(source_sequence)}"
        )
    
    def _synchronize_envs_parallel(
        self,
        target_env_ids,
        source_env_id: int,
        env_manager,
        training_step: int
    ):
        """
        Synchronize multiple target environments to one source in parallel.
        
        Args:
            target_env_ids: List of target environment indices
            source_env_id: Source environment index
            env_manager: Environment manager instance
            training_step: Current training step
        """
        source_sequence = copy.deepcopy(self._action_sequences[source_env_id])
        expected_gamefile = env_manager.gamefile[source_env_id]
        
        logger.info(
            f"[SYNC_PARALLEL] ALFWorld parallel sync: {len(target_env_ids)} targets "
            f"to source {source_env_id}, gamefile={expected_gamefile}, actions={len(source_sequence)}"
        )
        
        # Phase 1: Parallel reset
        env_manager.reset_envs_parallel(target_env_ids, gamefile=expected_gamefile)
        
        for target_id in target_env_ids:
            env_manager.memory.clear_single_env(target_id)
        
        # Phase 2: Parallel action replay
        if len(source_sequence) > 0:
            env_manager.replay_actions_parallel(target_env_ids, source_sequence)
        
        # Phase 3: Copy state and update synchronizer state
        for target_id in target_env_ids:
            env_manager.memory.clear_single_env(target_id)
            env_manager.copy_env_state(source_env_id, target_id)
            
            # Verify memory
            memory_identical = env_manager.memory.verify_memory_identical(source_env_id, target_id)
            assert memory_identical, (
                f"Memory verification failed: "
                f"env {target_id} memory is not identical to env {source_env_id}"
            )
            
            # Update synchronizer state
            self._current_observations[target_id] = self._current_observations[source_env_id]
            self._completed_flags[target_id] = False
            self._action_sequences[target_id] = copy.deepcopy(source_sequence)
            
            # Verify action sequences
            if len(source_sequence) > 0:
                self._verify_action_sequences_match(source_env_id, target_id)
        
        logger.warning(
            f"[SYNC_PARALLEL] ALFWorld completed parallel sync: {len(target_env_ids)} targets "
            f"synced to source {source_env_id}, actions_replayed={len(source_sequence)}"
        )
    
    def execute_sync(
        self,
        sync_mapping,
        env_manager,
        training_step: int
    ):
        """
        Execute synchronization for all mapped environments.
        
        Uses parallel sync if env.sync_parallel is True, otherwise sequential.
        """
        if len(sync_mapping) == 0:
            return
        
        start_time = time.time()
        
        # Check if parallel sync is enabled
        sync_parallel = False
        if hasattr(self.config, 'env'):
            if hasattr(self.config.env, 'sync_parallel'):
                sync_parallel = self.config.env.sync_parallel
        
        if sync_parallel:
            logger.info(f"Starting PARALLEL synchronization of {len(sync_mapping)} environments")
            logger.warning(
                f"[SYNC_EXECUTE] Begin PARALLEL sync at training_step={training_step}, "
                f"mapping={sync_mapping}"
            )
            
            # Group targets by source
            source_to_targets = {}
            for target_id, source_id in sync_mapping.items():
                if source_id not in source_to_targets:
                    source_to_targets[source_id] = []
                source_to_targets[source_id].append(target_id)
            
            # Sync each source's targets in parallel
            for source_id, target_ids in source_to_targets.items():
                self._synchronize_envs_parallel(
                    target_env_ids=target_ids,
                    source_env_id=source_id,
                    env_manager=env_manager,
                    training_step=training_step
                )
            
            total_time = time.time() - start_time
            logger.info(f"PARALLEL sync complete: {len(sync_mapping)} environments in {total_time:.1f}s")
            logger.warning(
                f"[SYNC_EXECUTE] Completed PARALLEL sync batch size={len(sync_mapping)}, "
                f"duration={total_time:.2f}s"
            )
        else:
            # Use sequential sync (base class behavior)
            logger.info(f"Starting SEQUENTIAL synchronization of {len(sync_mapping)} environments")
            logger.warning(
                f"[SYNC_EXECUTE] Begin sync at training_step={training_step}, "
                f"mapping={sync_mapping}"
            )
            
            for i, (target_id, source_id) in enumerate(sync_mapping.items()):
                env_start_time = time.time()
                logger.info(f"[{i+1}/{len(sync_mapping)}] Syncing env {target_id} to env {source_id}")
                
                self._synchronize_single_env(
                    target_env_id=target_id,
                    source_env_id=source_id,
                    env_manager=env_manager,
                    training_step=training_step
                )
                
                env_elapsed = time.time() - env_start_time
                logger.info(f"[{i+1}/{len(sync_mapping)}] Completed sync for env {target_id} in {env_elapsed:.1f}s")
            
            total_time = time.time() - start_time
            logger.info(f"Synchronization complete: {len(sync_mapping)} environments in {total_time:.1f}s")
            logger.warning(
                f"[SYNC_EXECUTE] Completed sync batch size={len(sync_mapping)}, "
                f"duration={total_time:.2f}s"
            )


def create_synchronizer(env_name: str, num_envs: int, config, group_size: int = 1):
    """
    Factory function to create the appropriate synchronizer.
    
    Args:
        env_name: Environment name (e.g., 'alfworld/AlfredTWEnv', 'arc-agi')
        num_envs: Number of parallel environments
        config: Configuration object
        group_size: Number of environments per group (used for ALFWorld)
    
    Returns:
        EnvironmentSynchronizerBase subclass instance
    """
    env_name_lower = env_name.lower() if env_name else ''
    
    if 'alfworld' in env_name_lower:
        logger.info(f"Creating ALFWorldSynchronizer with group_size={group_size}")
        return ALFWorldSynchronizer(num_envs, config, group_size)
    else:
        logger.info(f"Creating ARCSynchronizer for {env_name}")
        return ARCSynchronizer(num_envs, config)


# Backward compatibility alias
EnvironmentSynchronizer = ARCSynchronizer
