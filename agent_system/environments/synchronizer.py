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


class EnvironmentSynchronizer:
    """
    Tracks action sequences and manages environment synchronization.
    
    Enables underperforming environments to sync to high-performing ones
    by replaying action sequences.
    """
    
    def __init__(self, num_envs: int, config):
        """
        Initialize synchronizer for tracking and syncing environments.
        
        Args:
            num_envs: Number of parallel environments
            config: Configuration with sync parameters
        """
        self.num_envs = num_envs
        self.config = config
        
        # Track action sequences per environment
        self._action_sequences = {i: [] for i in range(num_envs)}
        
        # Track current scores and states
        self._current_scores = {i: 0 for i in range(num_envs)}
        self._current_states = {i: "NOT_PLAYED" for i in range(num_envs)}
        
        # Track which environments were synced
        self._sync_history = []
    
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
        """
        Record an action executed by an environment.
        
        Args:
            env_id: Environment index
            text_action: Raw text action
            action_id: Projected action ID
            action_data: Projected action data
            score_before: Score before action
            score_after: Score after action
            state_after: Game state after action
            training_step: Current training step
            step_idx: Step index within rollout
        """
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
        """
        Update current score and state for an environment.
        
        Args:
            env_id: Environment index
            score: Current score
            state: Current game state
        """
        self._current_scores[env_id] = score
        self._current_states[env_id] = state
    
    def get_action_sequence(self, env_id: int) -> List[ActionRecord]:
        """
        Get full action sequence for an environment.
        
        Args:
            env_id: Environment index
            
        Returns:
            List of ActionRecord for this environment
        """
        return self._action_sequences.get(env_id, [])
    
    def get_score(self, env_id: int) -> int:
        """Get current score for an environment."""
        return self._current_scores.get(env_id, 0)
    
    def get_state(self, env_id: int) -> str:
        """Get current state for an environment."""
        return self._current_states.get(env_id, "NOT_PLAYED")
    
    def evaluate_sync_policy(
        self,
        sync_score_gap: int,
        sync_strategy: str = 'random'
    ) -> Dict[int, int]:
        """
        Determine which environments should be synchronized and to which targets.
        
        Args:
            sync_score_gap: Score difference threshold for triggering sync
            sync_strategy: 'random', 'best_only', 'round_robin'
        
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
                f"underperformers={underperformers}, gap={sync_score_gap}, "
                f"strategy={sync_strategy}"
            )
            return {}
        
        logger.warning(
            f"[SYNC_POLICY] Preparing sync: scores={scores}, "
            f"max_score={max_score}, high_performers={high_performers}, "
            f"underperformers={underperformers}, gap={sync_score_gap}, "
            f"strategy={sync_strategy}"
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
            env_manager: ARCEnvironmentManager instance
            training_step: Current training step
        """
        import time
        start_time = time.time()
        
        logger.info(f"Starting synchronization of {len(sync_mapping)} environments")
        logger.warning(
            f"[SYNC_EXECUTE] Begin sync at training_step={training_step}, "
            f"mapping={sync_mapping}, score_snapshot={self._current_scores}"
        )
        
        for i, (target_id, source_id) in enumerate(sync_mapping.items()):
            env_start_time = time.time()
            logger.info(
                f"[{i+1}/{len(sync_mapping)}] Syncing env {target_id} "
                f"(score {self._current_scores[target_id]}) to env {source_id} "
                f"(score {self._current_scores[source_id]})"
            )
            logger.warning(
                f"[SYNC_EXECUTE] [{i+1}/{len(sync_mapping)}] "
                f"target_env={target_id}, source_env={source_id}, "
                f"target_score={self._current_scores[target_id]}, "
                f"source_score={self._current_scores[source_id]}, "
                f"actions_source={len(self._action_sequences[source_id])}, "
                f"actions_target={len(self._action_sequences[target_id])}"
            )
            
            self._synchronize_single_env(
                target_env_id=target_id,
                source_env_id=source_id,
                env_manager=env_manager,
                training_step=training_step
            )
            
            env_elapsed = time.time() - env_start_time
            total_elapsed = time.time() - start_time
            logger.info(
                f"[{i+1}/{len(sync_mapping)}] Completed sync for env {target_id} in {env_elapsed:.1f}s. "
                f"Total elapsed: {total_elapsed:.1f}s"
            )
        
        total_time = time.time() - start_time
        logger.info(f"Synchronization complete: {len(sync_mapping)} environments in {total_time:.1f}s")
        logger.warning(
            f"[SYNC_EXECUTE] Completed sync batch size={len(sync_mapping)}, "
            f"duration={total_time:.2f}s, score_snapshot={self._current_scores}"
        )
        
        # After all syncs complete, verify all synced environments have identical sequences
        if len(sync_mapping) > 1:
            self._verify_synchronized_environments(sync_mapping)
    
    def _synchronize_single_env(
        self,
        target_env_id: int,
        source_env_id: int,
        env_manager,
        training_step: int
    ):
        """
        Synchronize a single environment to match source environment's state.
        
        Process:
        1. Reset target environment API to initial state
        2. Replay source's actions to sync API state (score/state must match)
        3. Clear memory built during replay (may be non-deterministic)
        4. Copy memory directly from source (guaranteed identical)
        5. Keep observations from replay (match target's actual API state)
        6. Verify memory is identical
        
        This ensures:
        - API state: Synced via replay (target's API matches source's API)
        - Memory: Synced via direct copy (guaranteed identical)
        - Observations: From target's API (consistency with target's actual state)
        
        We do NOT copy observations from source because those came from source's API.
        Target's observations (from replay) correctly represent target's API state.
        
        Args:
            target_env_id: Environment to update
            source_env_id: Environment to copy from
            env_manager: ARCEnvironmentManager instance
            training_step: Current training step
        """
        # Deep copy source sequence immediately to avoid mutations during sync
        source_sequence = copy.deepcopy(self._action_sequences[source_env_id])
        expected_score = self._current_scores[source_env_id]
        expected_state = self._current_states[source_env_id]
        source_memory_length = env_manager.memory.get_memory_length(source_env_id)
        
        # Defensive check: Ensure source sequence is not empty
        if len(source_sequence) == 0:
            raise ValueError(
                f"Source environment {source_env_id} has empty action sequence. "
                f"Cannot sync to empty sequence."
            )
        
        # Log detailed info for debugging
        logger.info(
            f"Source env {source_env_id} state before sync: "
            f"actions={len(source_sequence)}, score={expected_score}, state={expected_state}, "
            f"memory_length={source_memory_length}"
        )
        logger.warning(
            f"[SYNC_SINGLE] target_env={target_env_id}, source_env={source_env_id}, "
            f"expected_score={expected_score}, expected_state={expected_state}, "
            f"source_actions={len(source_sequence)}, source_memory_length={source_memory_length}, "
            f"score_before_target={self._current_scores[target_env_id]}"
        )
        
        # Capture target's score BEFORE sync (for SyncRecord)
        score_before_sync = self._current_scores[target_env_id]
        
        logger.info(
            f"Syncing env {target_env_id} to env {source_env_id}: "
            f"replaying {len(source_sequence)} actions to rebuild state"
        )
        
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
        
        # Clear memory built during replay and copy from source
        # This ensures all synchronized environments have identical memory
        env_manager.memory.clear_single_env(target_env_id)
        
        # Copy memory from source to ensure identical state
        env_manager.copy_env_state(source_env_id, target_env_id)
        
        # Verify memory is now identical
        memory_identical = env_manager.memory.verify_memory_identical(source_env_id, target_env_id)
        assert memory_identical, (
            f"Memory verification failed: "
            f"env {target_env_id} memory is not identical to env {source_env_id}"
        )
        
        target_memory_length = env_manager.memory.get_memory_length(target_env_id)
        assert target_memory_length == source_memory_length, (
            f"Memory length mismatch: source={source_memory_length}, target={target_memory_length}"
        )
        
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
            f"score={final_score}, state={final_state}, actions_replayed={target_memory_length}"
        )
        
        self._current_scores[target_env_id] = final_score
        self._current_states[target_env_id] = final_state
        # Deep copy to avoid shared references between environments
        self._action_sequences[target_env_id] = copy.deepcopy(source_sequence)
        
        # Verify action sequences are identical
        target_sequence = self._action_sequences[target_env_id]
        if len(target_sequence) != len(source_sequence):
            raise AssertionError(
                f"Action sequence length mismatch after sync: "
                f"source={len(source_sequence)}, target={len(target_sequence)}"
            )
        
        # Verify each action matches
        for i, (src_action, tgt_action) in enumerate(zip(source_sequence, target_sequence)):
            if (src_action.text_action != tgt_action.text_action or 
                src_action.step_idx != tgt_action.step_idx):
                raise AssertionError(
                    f"Action mismatch at index {i}: "
                    f"source=({src_action.text_action}, idx={src_action.step_idx}), "
                    f"target=({tgt_action.text_action}, idx={tgt_action.step_idx})"
                )
        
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
    
    def _verify_synchronized_environments(self, sync_mapping: Dict[int, int]):
        """
        Verify that all synchronized environments have identical action sequences.
        
        Args:
            sync_mapping: Dict mapping {target_env_id: source_env_id}
        """
        # Get all unique source environments
        source_envs = list(set(sync_mapping.values()))
        
        if len(source_envs) == 1:
            # All targets synced to same source
            source_id = source_envs[0]
            source_seq = self._action_sequences[source_id]
            
            for target_id in sync_mapping.keys():
                target_seq = self._action_sequences[target_id]
                
                if len(target_seq) != len(source_seq):
                    raise AssertionError(
                        f"After sync, env {target_id} has {len(target_seq)} actions "
                        f"but source env {source_id} has {len(source_seq)} actions"
                    )
                
                # COMPREHENSIVE CHECK: Verify ALL actions match (not just first and last)
                # This catches subtle corruption in the middle of sequences
                if len(source_seq) > 0:
                    for i, (src_action, tgt_action) in enumerate(zip(source_seq, target_seq)):
                        # Check critical fields that define action identity
                        if (src_action.text_action != tgt_action.text_action or 
                            src_action.action_id != tgt_action.action_id or
                            src_action.step_idx != tgt_action.step_idx):
                            raise AssertionError(
                                f"After sync, env {target_id} action {i} differs from source {source_id}:\n"
                                f"  text_action: '{src_action.text_action}' vs '{tgt_action.text_action}'\n"
                                f"  action_id: {src_action.action_id} vs {tgt_action.action_id}\n"
                                f"  step_idx: {src_action.step_idx} vs {tgt_action.step_idx}\n"
                                f"  Total actions: {len(source_seq)}"
                            )
            
            logger.info(
                f"Verification successful: All {len(sync_mapping)} synchronized environments "
                f"have identical sequences of {len(source_seq)} actions (all actions verified)"
            )

