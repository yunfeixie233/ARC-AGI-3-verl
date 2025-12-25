# ALFWorld Group-Level Sync - Code Requirements

This document contains the code changes required to implement ALFWorld group-level synchronization using a clean inheritance-based design.

---

## 1. Architecture Overview

### Design Pattern: Base Class + Subclasses

```
EnvironmentSynchronizerBase (Abstract)
    |
    +-- ARCSynchronizer (ARC-AGI score-based sync)
    |
    +-- ALFWorldSynchronizer (ALFWorld observation-based group sync)
```

**Benefits:**
- Clear separation of concerns
- No conditional logic based on environment type
- Easy to add new environments (just create new subclass)
- Each class is smaller and easier to understand

---

## 2. Files to Modify

| File | Purpose |
|------|---------|
| `agent_system/environments/synchronizer.py` | Refactor to base + ARC + ALFWorld classes |
| `agent_system/environments/env_manager.py` | Add sync methods to AlfWorldEnvironmentManager |
| `agent_system/environments/env_package/alfworld/envs.py` | Add single-env methods to AlfworldWorker and AlfworldEnvs |
| `verl/trainer/main_ppo.py` | Use factory function to create appropriate synchronizer |
| `verl/trainer/ppo/ray_trainer.py` | Remove env_name from evaluate_sync_policy (handled by subclass) |

---

## 3. synchronizer.py - Complete Refactor

### 3.1 Imports and Data Classes

```python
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
```

### 3.2 Base Class

```python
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
        return self._action_sequences.get(env_id, [])
    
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
        import time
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
```

### 3.3 ARC Synchronizer (Score-based)

```python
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
        return self._current_scores.get(env_id, 0)
    
    def get_state(self, env_id: int) -> str:
        """Get current state for an environment."""
        return self._current_states.get(env_id, "NOT_PLAYED")
    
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
                f"max_score={max_score}, gap={sync_score_gap}"
            )
            return {}
        
        logger.warning(
            f"[SYNC_POLICY] ARC sync: high_performers={high_performers}, "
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
                f"Source environment {source_env_id} has empty action sequence."
            )
        
        score_before_sync = self._current_scores[target_env_id]
        
        logger.warning(
            f"[SYNC_SINGLE] ARC target={target_env_id}, source={source_env_id}, "
            f"expected_score={expected_score}, actions={len(source_sequence)}"
        )
        
        # Reset and replay
        env_manager.reset_single_env(target_env_id)
        env_manager.memory.clear_single_env(target_env_id)
        
        final_score, final_state = env_manager.replay_actions_on_env(
            target_env_id, source_sequence
        )
        
        assert final_score == expected_score, (
            f"Score mismatch: expected {expected_score}, got {final_score}"
        )
        assert final_state == expected_state, (
            f"State mismatch: expected {expected_state}, got {final_state}"
        )
        
        # Copy memory from source
        env_manager.memory.clear_single_env(target_env_id)
        env_manager.copy_env_state(source_env_id, target_env_id)
        
        # Verify memory
        memory_identical = env_manager.memory.verify_memory_identical(source_env_id, target_env_id)
        assert memory_identical, f"Memory verification failed"
        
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
```

### 3.4 ALFWorld Synchronizer (Observation-based Group Sync)

```python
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
            
            # Filter out completed environments
            active_envs = [eid for eid in group_envs if not self._completed_flags[eid]]
            
            if len(active_envs) <= 1:
                continue
            
            group_obs = {env_id: self._current_observations[env_id] for env_id in active_envs}
            
            if sync_strategy == 'random':
                source_id = random.choice(active_envs)
            elif sync_strategy == 'major':
                obs_counts = Counter(group_obs.values())
                majority_obs, _ = obs_counts.most_common(1)[0]
                source_candidates = [eid for eid, obs in group_obs.items() if obs == majority_obs]
                source_id = source_candidates[0]
            else:
                raise ValueError(f"Unknown sync_strategy for ALFWorld: '{sync_strategy}'")
            
            for target_id in active_envs:
                if target_id != source_id:
                    sync_mapping[target_id] = source_id
        
        if sync_mapping:
            logger.warning(
                f"[SYNC_POLICY] ALFWorld group sync: {len(sync_mapping)} envs to sync"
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
        assert memory_identical, f"Memory verification failed"
        
        # Update synchronizer state
        self._current_observations[target_env_id] = self._current_observations[source_env_id]
        self._completed_flags[target_env_id] = False
        self._action_sequences[target_env_id] = copy.deepcopy(source_sequence)
        
        # Verify action sequences
        if len(source_sequence) > 0:
            self._verify_action_sequences_match(source_env_id, target_env_id)
```

### 3.5 Factory Function

```python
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
```

---

## 4. env_manager.py Changes (AlfWorldEnvironmentManager)

### 4.1 Add attributes to `__init__()` (after line 154)

```python
# ADD THESE 2 LINES (pre_text_obs already initialized in reset())
self.synchronizer = None            # Set by trainer if sync enabled
self.current_training_step = 0      # Set by trainer during sync
```

### 4.2 Add sync recording to `step()` (after line 209, after `self.current_obs = text_obs`)

```python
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
```

### 4.3 Add `reset_single_env()` method

```python
def reset_single_env(self, env_id: int, gamefile: str = None) -> Tuple[Any, Dict]:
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
```

### 4.4 Add `step_single_env_with_memory()` method

```python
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
```

### 4.5 Add `replay_actions_on_env()` method

```python
def replay_actions_on_env(self, env_id: int, action_sequence: List) -> str:
    """Replay action sequence on environment."""
    for record in action_sequence:
        obs, reward, done, info = self.step_single_env_with_memory(
            env_id=env_id,
            action=record.text_action,  # Use text_action field
            record_to_synchronizer=False
        )
        if done:
            break
    
    return self.current_obs[env_id]
```

### 4.6 Add `copy_env_state()` method

```python
def copy_env_state(self, source_env_id: int, target_env_id: int):
    """Copy memory and state from source to target."""
    self.memory.copy_memory(source_env_id, target_env_id)
    self.current_action_histories[target_env_id] = list(self.current_action_histories[source_env_id])
    self.current_obs[target_env_id] = self.current_obs[source_env_id]
    self.pre_text_obs[target_env_id] = self.pre_text_obs[source_env_id]
    self.completed_flags[target_env_id] = self.completed_flags[source_env_id]
```

---

## 5. envs.py Changes (AlfworldWorker and AlfworldEnvs)

### 5.1 Add `load_and_reset()` to AlfworldWorker (after `reset()` method)

```python
def load_and_reset(self, gamefile: str):
    """Load a specific game file and reset. Used for synchronization."""
    self.env.load(gamefile)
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
```

### 5.2 Add `reset_single_env()` to AlfworldEnvs

```python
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
```

### 5.3 Add `step_single_env()` to AlfworldEnvs

```python
def step_single_env(self, env_id: int, action: str):
    """Step a specific worker."""
    future = self.workers[env_id].step.remote(action)
    obs, scores, dones, info = ray.get(future)
    
    for k in info.keys():
        info[k] = info[k][0]
    self.prev_admissible_commands[env_id] = info['admissible_commands']
    
    reward = compute_reward(info, self.multi_modal)
    
    return obs[0], reward, dones[0], info
```

---

## 6. main_ppo.py Changes

Replace existing synchronizer initialization with factory function:

```python
if config.env.get('enable_sync', False):
    if not config.env.get('enable_persistence', False):
        raise ValueError("enable_sync=True requires enable_persistence=True")
    
    from agent_system.environments.synchronizer import create_synchronizer
    num_train_envs = config.data.train_batch_size * config.env.rollout.n
    
    # Determine group_size based on environment
    env_name = config.env.env_name if hasattr(config.env, 'env_name') else ''
    if 'alfworld' in env_name.lower():
        group_size = config.env.rollout.n
    else:
        group_size = 1
    
    synchronizer = create_synchronizer(
        env_name=env_name,
        num_envs=num_train_envs,
        config=config,
        group_size=group_size
    )
    envs.synchronizer = synchronizer
    
    print(f"Environment synchronization enabled for {num_train_envs} training environments")
    print(f"  Synchronizer type: {type(synchronizer).__name__}")
    if group_size > 1:
        print(f"  Group-level sync with group_size={group_size}, num_groups={num_train_envs // group_size}")
```

---

## 7. ray_trainer.py Changes (_execute_synchronization method)

Simplified since subclass handles environment-specific logic:

```python
def _execute_synchronization(self):
    """Execute environment synchronization between training steps."""
    if not hasattr(self.envs, 'synchronizer') or self.envs.synchronizer is None:
        return
    
    self.envs.current_training_step = self.global_steps
    
    # Build kwargs based on synchronizer type
    from agent_system.environments.synchronizer import ARCSynchronizer, ALFWorldSynchronizer
    
    if isinstance(self.envs.synchronizer, ALFWorldSynchronizer):
        sync_mapping = self.envs.synchronizer.evaluate_sync_policy(
            sync_strategy=self.config.env.get('sync_strategy', 'random')
        )
    else:
        # ARC or default
        sync_mapping = self.envs.synchronizer.evaluate_sync_policy(
            sync_score_gap=self.config.env.get('sync_score_gap', 2),
            sync_strategy=self.config.env.get('sync_strategy', 'random')
        )
    
    if len(sync_mapping) == 0:
        return
    
    logger.warning(
        f"[SYNC_TRIGGER] training_step={self.global_steps}, "
        f"sync_mapping={sync_mapping}, num_synced={len(sync_mapping)}"
    )
    
    self.envs.synchronizer.execute_sync(
        sync_mapping=sync_mapping,
        env_manager=self.envs,
        training_step=self.global_steps
    )
```

---

## 8. Configuration

```yaml
env:
  env_name: 'alfworld/AlfredTWEnv'
  enable_persistence: true
  enable_sync: true
  sync_strategy: 'major'  # 'random' or 'major' for ALFWorld; 'random', 'best_only', 'round_robin' for ARC
  sync_frequency: 1
  sync_score_gap: 2       # ARC only
  rollout:
    n: 8

data:
  train_batch_size: 16
```

---

## 9. Implementation Checklist

### Phase 1: synchronizer.py
- [ ] Create `EnvironmentSynchronizerBase` abstract class
- [ ] Create `ARCSynchronizer` (refactor existing code)
- [ ] Create `ALFWorldSynchronizer` (new)
- [ ] Create `create_synchronizer()` factory function
- [ ] Add backward compatibility alias

### Phase 2: main_ppo.py
- [ ] Import `create_synchronizer` instead of `EnvironmentSynchronizer`
- [ ] Use factory function to create synchronizer

### Phase 3: ray_trainer.py
- [ ] Update `_execute_synchronization()` to use isinstance checks
- [ ] Call correct `evaluate_sync_policy()` signature per type

### Phase 4: env_manager.py
- [ ] Add `self.synchronizer = None`, `self.current_training_step = 0`
- [ ] Add sync recording block to `step()`
- [ ] Add: `reset_single_env()`, `step_single_env_with_memory()`, `replay_actions_on_env()`, `copy_env_state()`

### Phase 5: envs.py
- [ ] Add `load_and_reset()` to AlfworldWorker
- [ ] Add `reset_single_env()`, `step_single_env()` to AlfworldEnvs

### Phase 6: Testing
- [ ] Verify ARC-AGI sync still works (backward compatibility)
- [ ] Test ALFWorld with `enable_sync=false`
- [ ] Test ALFWorld with `sync_strategy=random`
- [ ] Test ALFWorld with `sync_strategy=major`

---

## 10. Verification After Sync

```python
assert env_manager.memory.verify_memory_identical(source, target)
assert env_manager.current_action_histories[target] == env_manager.current_action_histories[source]
assert env_manager.current_obs[target] == env_manager.current_obs[source]
assert synchronizer._action_sequences[target] == synchronizer._action_sequences[source]
if isinstance(synchronizer, ALFWorldSynchronizer):
    assert env_manager.gamefile[target] == env_manager.gamefile[source]
```
