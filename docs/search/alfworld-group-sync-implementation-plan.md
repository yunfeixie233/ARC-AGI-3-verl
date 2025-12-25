# ALFWorld Group-Level Synchronization Implementation Plan

## Overview

This document describes how to implement group-level environment synchronization for ALFWorld by adapting the existing ARC-AGI synchronization mechanism.

---

## 1. Understanding ARC-AGI Sync Mechanism

### 1.1 Core Components

**File**: `agent_system/environments/synchronizer.py`

The ARC-AGI sync system has three main components:

1. **ActionRecord** (dataclass): Stores a single action with metadata
   - `text_action`: Raw text action
   - `action_id`: Projected action ID
   - `action_data`: Projected action data
   - `score_before` / `score_after`: Scores around the action
   - `step_idx`, `training_step`, `timestamp`

2. **SyncRecord** (dataclass): Logs synchronization events
   - Source/target env IDs
   - Expected and actual scores
   - Success/failure status

3. **EnvironmentSynchronizer**: Main controller class
   - Tracks action sequences per environment
   - Evaluates sync policy (which envs to sync)
   - Executes sync by replaying actions

### 1.2 ARC-AGI Sync Trigger Condition

**File**: `agent_system/environments/synchronizer.py`, lines 155-217

```python
def evaluate_sync_policy(self, sync_score_gap: int, sync_strategy: str = 'random'):
    scores = {env_id: self._current_scores[env_id] for env_id in range(self.num_envs)}
    max_score = max(scores.values())
    
    # High performers: environments at max score
    high_performers = [env_id for env_id, score in scores.items() if score == max_score]
    
    # Underperformers: environments with score < (max - gap)
    underperformers = [env_id for env_id, score in scores.items() 
                       if (max_score - score) >= sync_score_gap]
```

**Trigger condition (ARC-AGI)**: Sync when `max_score - env_score >= sync_score_gap`

### 1.3 ARC-AGI Sync Execution

**File**: `agent_system/environments/synchronizer.py`, lines 283-445

The sync process:
1. **Reset target environment** to initial state
2. **Replay source's action sequence** on target
3. **Clear and copy memory** from source to target
4. **Verify** score and state match

```python
def _synchronize_single_env(self, target_env_id, source_env_id, env_manager, training_step):
    source_sequence = copy.deepcopy(self._action_sequences[source_env_id])
    
    env_manager.reset_single_env(target_env_id)
    env_manager.memory.clear_single_env(target_env_id)
    
    final_score, final_state = env_manager.replay_actions_on_env(target_env_id, source_sequence)
    
    # Verify
    assert final_score == expected_score
    assert final_state == expected_state
    
    # Copy memory
    env_manager.copy_env_state(source_env_id, target_env_id)
```

### 1.4 Where Sync Is Called

**File**: `verl/trainer/ppo/ray_trainer.py`, lines 1018-1049, 1426-1431

```python
def _execute_synchronization(self):
    """Execute environment synchronization between training steps."""
    sync_mapping = self.envs.synchronizer.evaluate_sync_policy(
        sync_score_gap=self.config.env.get('sync_score_gap', 2),
        sync_strategy=self.config.env.get('sync_strategy', 'random')
    )
    
    if len(sync_mapping) == 0:
        return
    
    self.envs.synchronizer.execute_sync(
        sync_mapping=sync_mapping,
        env_manager=self.envs,
        training_step=self.global_steps
    )
```

Called in `fit()` after training step:
```python
if self.config.env.get('enable_sync', False):
    sync_frequency = self.config.env.get('sync_frequency', 1)
    if self.global_steps % sync_frequency == 0:
        self._execute_synchronization()
```

---

## 2. ALFWorld Parallel Setup

### 2.1 Environment Structure

With `train_batch_size=16` and `group_size=8`:
- **16 different tasks** (gamefiles): Each group has a unique task
- **8 environments per task**: Workers 0-7 share gamefile 0, workers 8-15 share gamefile 1, etc.
- **Total 128 environments**: 16 groups x 8 envs

**Seeding** (`agent_system/environments/env_package/alfworld/envs.py`, line 234):
```python
worker = env_worker.remote(config, seed + (i // self.group_n), base_env, ...)
```

Workers in the same group get the same seed = same gamefile = same task.

### 2.2 Group Index Calculation

For environment `env_id`:
- **Group index**: `group_idx = env_id // group_size`
- **Index within group**: `intra_group_idx = env_id % group_size`
- **First env in group**: `group_start = group_idx * group_size`
- **Envs in group**: `range(group_start, group_start + group_size)`

Example with `group_size=8`:
| env_id | group_idx | intra_group_idx |
|--------|-----------|-----------------|
| 0-7    | 0         | 0-7             |
| 8-15   | 1         | 0-7             |
| 16-23  | 2         | 0-7             |

---

## 3. State Diversity Tracking (Existing)

### 3.1 How States Are Represented

**File**: `agent_system/environments/env_manager.py`, lines 238-280

```python
def get_state_representations(self, mode="action_history"):
    states = []
    for i in range(len(self.current_obs)):
        if self.completed_flags[i]:
            continue
        
        task = self.gamefile[i]  # Task identifier
        
        if mode == "observation":
            states.append((task, self.current_obs[i]))
        else:  # action_history
            states.append((task, tuple(self.current_action_histories[i])))
    
    return states
```

### 3.2 How Diversity Is Computed

**File**: `agent_system/multi_turn_rollout/rollout_loop.py`, lines 479-525

```python
def _compute_state_diversity(self, envs, mode="action_history"):
    hashable_states = envs.get_state_representations(mode=mode)
    state_counts = Counter(hashable_states)
    k = len(state_counts)  # Number of unique states
    return k, frequency_dict
```

**Important**: State key is `(gamefile, observation)`, so states from different groups never match.

### 3.3 Where Diversity Is Logged

**File**: `agent_system/multi_turn_rollout/rollout_loop.py`, lines 1307-1320

```python
if hasattr(envs, 'get_state_representations'):
    # ALFWorld: log both modes
    k_action, freq_action = self._compute_state_diversity(envs, mode="action_history")
    self._log_state_diversity_to_wandb(k_action, freq_action, global_step, suffix="_by_action")
    
    k_obs, freq_obs = self._compute_state_diversity(envs, mode="observation")
    self._log_state_diversity_to_wandb(k_obs, freq_obs, global_step, suffix="_by_obs")
```

---

## 4. Problem Statement

### 4.1 The Fairness Issue

In **persistence mode**, environments that didn't complete continue from their previous states.

Within a group of 8 environments (same task):
- Some may have made progress (easier states)
- Others may be stuck (harder states)

When comparing outcomes:
- 2 successes vs 6 failures doesn't mean the 2 are better
- They may have started from easier states

### 4.2 Solution: Group-Level Sync

At the **end of each training step**, synchronize all 8 environments in a group to the **same starting state** for the next training step.

This ensures:
- Fair comparison of agent actions
- Meaningful reward variance within groups
- Consistent GiGPO advantage computation

---

## 5. ALFWorld Sync Design

### 5.1 Key Differences from ARC-AGI

| Aspect | ARC-AGI | ALFWorld |
|--------|---------|----------|
| Trigger condition | Score gap (score-based) | State clustering (observation-based) |
| Scope | Global (all envs) | Per-group (8 envs per group) |
| Target selection | Best scorer | Majority cluster / Random |
| Purpose | Catch up slow learners | Ensure fair comparison |

### 5.2 Configuration Options

```yaml
env:
  enable_persistence: true     # Required
  enable_sync: true            # Enable group-level sync
  sync_strategy: 'random'      # 'random' or 'major'
  sync_frequency: 1            # Every N training steps
```

### 5.3 Sync Strategies

**7a. `sync_strategy="random"` (ALFWorld)**:
- For each group, randomly pick 1 of the 8 environments as target
- Synchronize other 7 to the target's state

**7b. `sync_strategy="major"` (ALFWorld)**:
- Find most frequent observation/state among 8 environments
- Pick one environment from majority cluster as target
- Synchronize other 7 to the target's state

---

## 6. Implementation Plan

> **UPDATE**: Section 8A describes the **unified approach** that modifies the existing `EnvironmentSynchronizer` class instead of creating a separate file. The code below shows the ALFWorld-specific logic that will be integrated into `synchronizer.py` via the `_evaluate_alfworld_sync_policy()` method.

### 6.1 ALFWorld Sync Logic (Reference Implementation)

**NOTE**: This code is now integrated into `agent_system/environments/synchronizer.py` as the `_evaluate_alfworld_sync_policy()` method. See Section 8A.2 for the complete unified implementation.

**Original design (for reference)**:

```python
import copy
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Any


@dataclass
class AlfWorldActionRecord:
    """Single action executed in ALFWorld environment."""
    action: str                    # Projected action string
    observation_after: str         # Observation after action
    step_idx: int                  # Step index within rollout
    training_step: int             # Training step
    timestamp: float = field(default_factory=time.time)


@dataclass
class AlfWorldSyncRecord:
    """Record of a single sync operation."""
    source_env_id: int
    target_env_id: int
    group_idx: int
    training_step: int
    source_action_count: int
    strategy: str
    timestamp: float = field(default_factory=time.time)


class AlfWorldSynchronizer:
    """
    Group-level synchronizer for ALFWorld environments.
    
    Unlike ARC-AGI (score-based), ALFWorld sync uses observation-based
    clustering to select sync targets within each group.
    
    Key differences from ARC-AGI EnvironmentSynchronizer:
    - Per-group sync instead of global
    - Observation-based target selection instead of score-based
    - No score verification (ALFWorld doesn't have intermediate scores)
    """
    
    def __init__(self, num_envs: int, group_size: int, config):
        self.num_envs = num_envs
        self.group_size = group_size
        self.num_groups = num_envs // group_size
        self.config = config
        
        # Track action sequences per environment
        self._action_sequences: Dict[int, List[AlfWorldActionRecord]] = {
            i: [] for i in range(num_envs)
        }
        
        # Track current observations per environment
        self._current_observations: Dict[int, str] = {
            i: "" for i in range(num_envs)
        }
        
        # Track completed environments
        self._completed_flags: Dict[int, bool] = {
            i: False for i in range(num_envs)
        }
        
        # Sync history for logging
        self._sync_history: List[AlfWorldSyncRecord] = []
    
    def record_action(self, env_id: int, action: str, observation: str, 
                      step_idx: int, training_step: int):
        """Record an action for replay."""
        record = AlfWorldActionRecord(
            action=action,
            observation_after=observation,
            step_idx=step_idx,
            training_step=training_step
        )
        self._action_sequences[env_id].append(record)
    
    def update_observation(self, env_id: int, observation: str):
        """Update current observation for an environment."""
        self._current_observations[env_id] = observation
    
    def update_completed(self, env_id: int, completed: bool):
        """Mark environment as completed or active."""
        self._completed_flags[env_id] = completed
    
    def clear_action_sequence(self, env_id: int):
        """Clear action sequence for an environment (on reset)."""
        self._action_sequences[env_id] = []
    
    def get_action_sequence(self, env_id: int) -> List[AlfWorldActionRecord]:
        """Get action sequence for an environment."""
        return self._action_sequences[env_id]
    
    def evaluate_sync_policy(self, sync_strategy: str = 'random') -> Dict[int, int]:
        """
        Evaluate which environments to sync within each group.
        
        Returns:
            Dict mapping {target_env_id: source_env_id}
        """
        sync_mapping = {}
        
        for group_idx in range(self.num_groups):
            group_start = group_idx * self.group_size
            group_envs = list(range(group_start, group_start + self.group_size))
            
            # Filter out completed environments
            active_envs = [eid for eid in group_envs 
                          if not self._completed_flags[eid]]
            
            if len(active_envs) <= 1:
                # Nothing to sync if 0 or 1 active envs
                continue
            
            # Get current observations for active envs
            group_obs = {env_id: self._current_observations[env_id] 
                        for env_id in active_envs}
            
            if sync_strategy == 'random':
                # Random selection: pick any active env as source
                source_id = random.choice(active_envs)
            
            elif sync_strategy == 'major':
                # Majority selection: find most common observation
                obs_counts = Counter(group_obs.values())
                majority_obs, _ = obs_counts.most_common(1)[0]
                
                # Pick one env with majority observation as source
                source_candidates = [eid for eid, obs in group_obs.items() 
                                    if obs == majority_obs]
                source_id = source_candidates[0]  # First one (deterministic)
            
            else:
                raise ValueError(f"Unknown sync_strategy: {sync_strategy}")
            
            # Add all other active envs to sync to source
            for target_id in active_envs:
                if target_id != source_id:
                    sync_mapping[target_id] = source_id
        
        return sync_mapping
    
    def execute_sync(self, sync_mapping: Dict[int, int], env_manager: Any, 
                     training_step: int) -> List[AlfWorldSyncRecord]:
        """
        Execute synchronization based on the mapping.
        
        Args:
            sync_mapping: Dict mapping {target_env_id: source_env_id}
            env_manager: AlfWorldEnvironmentManager instance
            training_step: Current training step for logging
            
        Returns:
            List of sync records
        """
        sync_records = []
        
        for target_id, source_id in sync_mapping.items():
            record = self._synchronize_single_env(
                target_env_id=target_id,
                source_env_id=source_id,
                env_manager=env_manager,
                training_step=training_step
            )
            sync_records.append(record)
            self._sync_history.append(record)
        
        return sync_records
    
    def _synchronize_single_env(self, target_env_id: int, source_env_id: int,
                                 env_manager: Any, training_step: int) -> AlfWorldSyncRecord:
        """
        Synchronize a single target environment to source.
        
        Steps:
        1. Get source's gamefile and action sequence
        2. Reset target to SAME gamefile as source
        3. Clear target's memory
        4. Replay source's action sequence on target
        5. Copy memory and state from source to target
        6. Copy action sequence in synchronizer
        """
        source_sequence = copy.deepcopy(self._action_sequences[source_env_id])
        source_gamefile = env_manager.gamefile[source_env_id]  # CRITICAL: Get source's game
        group_idx = target_env_id // self.group_size
        
        # Reset target to SAME gamefile as source (prevents game cycling bug)
        env_manager.reset_single_env(target_env_id, gamefile=source_gamefile)
        env_manager.memory.clear_single_env(target_env_id)
        
        # Clear synchronizer's action sequence for target
        self._action_sequences[target_env_id] = []
        
        # Clear completed flag for target (in case it was set)
        self._completed_flags[target_env_id] = False
        
        # Replay source's actions on target
        if len(source_sequence) > 0:
            env_manager.replay_actions_on_env(target_env_id, source_sequence)
        
        # Copy state from source to target
        env_manager.copy_env_state(source_env_id, target_env_id)
        
        # Copy action sequence in synchronizer
        self._action_sequences[target_env_id] = copy.deepcopy(source_sequence)
        
        # Copy observation in synchronizer
        self._current_observations[target_env_id] = self._current_observations[source_env_id]
        
        # Verify gamefiles match after sync
        assert env_manager.gamefile[target_env_id] == source_gamefile, \
            f"Gamefile mismatch after sync: target={env_manager.gamefile[target_env_id]}, source={source_gamefile}"
        
        # Create sync record
        record = AlfWorldSyncRecord(
            source_env_id=source_env_id,
            target_env_id=target_env_id,
            group_idx=group_idx,
            training_step=training_step,
            source_action_count=len(source_sequence),
            strategy=self.config.env.get('sync_strategy', 'random')
        )
        
        return record
    
    def get_sync_stats(self) -> Dict[str, Any]:
        """Get statistics about sync operations."""
        return {
            'total_syncs': len(self._sync_history),
            'syncs_by_group': Counter(r.group_idx for r in self._sync_history),
            'avg_actions_replayed': (
                sum(r.source_action_count for r in self._sync_history) / 
                len(self._sync_history) if self._sync_history else 0
            )
        }
```

### 6.2 Extend AlfWorldEnvironmentManager

**File**: `agent_system/environments/env_manager.py` (AlfWorldEnvironmentManager class)

#### 6.2.1 Fix `__init__()` - Add Missing Attributes

```python
def __init__(self, envs, projection_f, config):
    self.memory = SimpleMemory()
    super().__init__(envs, projection_f, config)
    
    # Persistence support
    self.persistence_enabled = self.config.env.get('enable_persistence', False)
    self.first_reset_done = False
    self.tasks = []
    
    # Action history tracking for state diversity
    self.current_action_histories = []
    self.current_obs = []
    self.completed_flags = []
    
    # ADD THESE FOR SYNC SUPPORT:
    self.pre_text_obs = []              # Will be populated in reset()
    self.synchronizer = None            # Set by trainer if sync enabled
    self.current_training_step = 0      # Set by trainer during sync
```

#### 6.2.2 Fix `step()` - Add Sync Recording

After line 209 in `step()`, add:

```python
def step(self, text_actions: List[str]):
    actions, valids = self.projection_f(text_actions, self.envs.get_admissible_commands)
    text_obs, image_obs, rewards, dones, infos = self.envs.step(actions)
    
    # Update action histories
    for i, action in enumerate(actions):
        self.current_action_histories[i].append(action)
    
    self.memory.store({'text_obs': self.pre_text_obs, 'action': actions})
    self.pre_text_obs = text_obs
    self.current_obs = text_obs
    
    # ===== ADD THIS BLOCK =====
    # Record to synchronizer if enabled
    if self.synchronizer is not None:
        for i in range(len(actions)):
            self.synchronizer.record_action(
                env_id=i,
                action=actions[i],
                observation=text_obs[i],
                step_idx=len(self.current_action_histories[i]),
                training_step=self.current_training_step
            )
            self.synchronizer.update_observation(i, text_obs[i])
    # ===== END BLOCK =====
    
    # ... rest of method
```

#### 6.2.3 Add New Methods for Single-Env Operations

```python
def reset_single_env(self, env_id: int, gamefile: str = None) -> Tuple[Any, Dict]:
    """Reset a single environment (for synchronization).
    
    Args:
        env_id: Environment index to reset
        gamefile: If provided, load this specific game file (for sync).
                  If None, perform regular reset (may advance to next game).
    """
    # Call worker's reset with optional gamefile for sync
    obs, info = self.envs.reset_single_env(env_id, gamefile=gamefile)
    
    # Update internal state
    self.current_obs[env_id] = obs
    self.current_action_histories[env_id] = []
    self.completed_flags[env_id] = False
    self.tasks[env_id] = self._extract_single_task(obs)
    self.pre_text_obs[env_id] = obs
    
    # Update gamefile from info
    if 'extra.gamefile' in info:
        self.gamefile[env_id] = info['extra.gamefile']
    
    # Update synchronizer
    if self.synchronizer is not None:
        self.synchronizer.update_observation(env_id, obs)
        self.synchronizer.update_completed(env_id, False)
        self.synchronizer.clear_action_sequence(env_id)  # Clear action sequence on reset
    
    return obs, info

def step_single_env_with_memory(self, env_id: int, action: str, record_to_synchronizer: bool = True):
    """Execute action on single env and record to memory.
    
    Args:
        env_id: Environment index
        action: Action string to execute
        record_to_synchronizer: If True, record to synchronizer (False during replay)
        
    Returns:
        (obs, reward, done, info) tuple
    """
    # Step the single worker via AlfworldEnvs helper
    obs, reward, done, info = self.envs.step_single_env(env_id, action)
    
    # Record to memory (single-env mode)
    self.memory.store_single(env_id, {
        'text_obs': self.pre_text_obs[env_id],
        'action': action
    })
    
    # Update state
    self.pre_text_obs[env_id] = obs
    self.current_obs[env_id] = obs
    self.current_action_histories[env_id].append(action)
    
    # Record to synchronizer if enabled (use record_action_simple for ALFWorld)
    if record_to_synchronizer and self.synchronizer is not None:
        self.synchronizer.record_action_simple(
            env_id=env_id,
            action=action,
            observation=obs,
            step_idx=len(self.current_action_histories[env_id]),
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

def replay_actions_on_env(self, env_id: int, action_sequence: List) -> str:
    """Replay action sequence on environment.
    
    Args:
        env_id: Environment index
        action_sequence: List of ActionRecord objects from synchronizer
        
    Returns:
        Final observation text after replay
    """
    for record in action_sequence:
        obs, reward, done, info = self.step_single_env_with_memory(
            env_id=env_id,
            action=record.text_action,  # CORRECT: Use text_action field from ActionRecord
            record_to_synchronizer=False  # Don't re-record during replay
        )
        if done:
            break
    
    return self.current_obs[env_id]

def copy_env_state(self, source_env_id: int, target_env_id: int):
    """Copy memory and state from source to target."""
    self.memory.copy_memory(source_env_id, target_env_id)
    
    # Copy action history
    self.current_action_histories[target_env_id] = list(self.current_action_histories[source_env_id])
    
    # Copy other state
    self.current_obs[target_env_id] = self.current_obs[source_env_id]
    self.pre_text_obs[target_env_id] = self.pre_text_obs[source_env_id]
    self.completed_flags[target_env_id] = self.completed_flags[source_env_id]
```

### 6.3 Extend AlfworldWorker and AlfworldEnvs

**File**: `agent_system/environments/env_package/alfworld/envs.py`

#### 6.3.1 Add load_and_reset to AlfworldWorker

Add this method to `AlfworldWorker` class (after `reset` method):

```python
def load_and_reset(self, gamefile: str):
    """Load a specific game file and reset.
    
    Used for synchronization to ensure target env uses same game as source.
    
    Args:
        gamefile: Path to the game file to load
        
    Returns:
        (obs, infos) tuple same as reset()
    """
    # Load the specific game file
    self.env.load(gamefile)
    
    # Reset the environment (now playing the loaded game)
    obs, infos = self.env.reset()
    
    # Update internal state (same as regular reset)
    self.first_reset_done = True
    self.completed = False
    self.episode_step_count = 0
    self.last_text_obs = obs[0]
    
    # Flatten for storage
    info_flat = {}
    for k, v in infos.items():
        info_flat[k] = v[0] if hasattr(v, '__getitem__') else v
    info_flat['observation_text'] = obs[0]
    self.last_info = info_flat
    
    infos['observation_text'] = obs
    infos['did_reset'] = [True]
    return obs, infos
```

#### 6.3.2 Add single-env methods to AlfworldEnvs

```python
def reset_single_env(self, env_id: int, gamefile: str = None):
    """Reset a specific worker, optionally loading a specific game file.
    
    Args:
        env_id: Worker index to reset
        gamefile: If provided, load this specific game file (for sync)
                  If None, perform regular reset (advances to next game)
    """
    if gamefile is not None:
        # Sync mode: load specific game file
        future = self.workers[env_id].load_and_reset.remote(gamefile)
    else:
        # Normal mode: regular reset
        future = self.workers[env_id].reset.remote(skip_reset=False)
    
    obs, info = ray.get(future)
    
    # Flatten info
    for k in info.keys():
        info[k] = info[k][0]
    self.prev_admissible_commands[env_id] = info['admissible_commands']
    
    return obs[0], info

def step_single_env(self, env_id: int, action: str):
    """Step a specific worker."""
    future = self.workers[env_id].step.remote(action)
    obs, scores, dones, info = ray.get(future)
    
    # Flatten info
    for k in info.keys():
        info[k] = info[k][0]
    self.prev_admissible_commands[env_id] = info['admissible_commands']
    
    reward = compute_reward(info, self.multi_modal)
    
    return obs[0], reward, dones[0], info
```

### 6.4 Modify ray_trainer.py

> **See Section 8A.3** for the complete updated implementation.

Update `_execute_synchronization()` to pass `env_name` to unified `evaluate_sync_policy()`:

```python
def _execute_synchronization(self):
    """Execute environment synchronization between training steps."""
    if not hasattr(self.envs, 'synchronizer') or self.envs.synchronizer is None:
        return
    
    self.envs.current_training_step = self.global_steps
    
    # UNIFIED: Pass env_name for internal branching
    sync_mapping = self.envs.synchronizer.evaluate_sync_policy(
        env_name=self.config.env.env_name,  # NEW: required parameter
        sync_strategy=self.config.env.get('sync_strategy', 'random'),
        sync_score_gap=self.config.env.get('sync_score_gap', 2)
    )
    
    if len(sync_mapping) == 0:
        return
    
    self.envs.synchronizer.execute_sync(
        sync_mapping=sync_mapping,
        env_manager=self.envs,
        training_step=self.global_steps
    )
```

### 6.5 Initialize Synchronizer in main_ppo.py

> **See Section 8A.4** for the complete updated implementation.

**File**: `verl/trainer/main_ppo.py`

Update initialization to pass `group_size` for unified synchronizer:

```python
if config.env.get('enable_sync', False):
    if not config.env.get('enable_persistence', False):
        raise ValueError("enable_sync=True requires enable_persistence=True")
    
    from agent_system.environments.synchronizer import EnvironmentSynchronizer
    num_train_envs = config.data.train_batch_size * config.env.rollout.n
    
    # UNIFIED: Determine group_size based on environment
    env_name = config.env.env_name.lower()
    if 'alfworld' in env_name:
        group_size = config.env.rollout.n  # 8 environments per group
    else:
        group_size = 1  # ARC-AGI: no grouping (global sync)
    
    synchronizer = EnvironmentSynchronizer(
        num_envs=num_train_envs,
        config=config,
        group_size=group_size  # NEW parameter
    )
    envs.synchronizer = synchronizer
```

---

## 7. Data Flow

### 7.1 Action Recording (During Rollout)

```
For each step in vanilla_multi_turn_loop():
1. Model generates text_actions
2. envs.step(text_actions) called
3. AlfWorldEnvironmentManager.step() executes:
   a. Projects text_actions to valid actions
   b. Calls envs.step(actions)
   c. Updates current_action_histories, current_obs
   d. Records to synchronizer.record_action() if enabled
   e. Clears memory on done (persistence mode)
```

### 7.2 Sync Execution (Between Training Steps)

```
After training step completes:
1. ray_trainer._execute_synchronization() called
2. synchronizer.evaluate_sync_policy() returns sync_mapping
   - For each group: select source, map targets -> source
3. synchronizer.execute_sync() for each (target, source):
   a. env_manager.reset_single_env(target)
   b. env_manager.memory.clear_single_env(target)
   c. env_manager.replay_actions_on_env(target, source_sequence)
   d. env_manager.copy_env_state(source, target)
4. All envs in group now start from same state
```

---

## 8. Critical Implementation Details (ALFWorld vs ARC-AGI Differences)

This section documents key differences between ALFWorld and ARC-AGI implementations that MUST be addressed for sync to work correctly.

### 8.1 Missing Attribute Initialization in AlfWorldEnvironmentManager

**Problem**: ARC-AGI initializes sync-related attributes in `__init__`, but ALFWorld does NOT.

**ARC-AGI** (`arc_env_manager.py` lines 55-64):
```python
class ARCEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config):
        ...
        self.pre_obs = []                   # Initialized
        self.synchronizer = None            # Initialized
        self.previous_info_list = []        # Initialized
        self.current_training_step = 0      # Initialized
```

**ALFWorld** (`env_manager.py` lines 141-154) - MISSING these attributes:
```python
class AlfWorldEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)
        
        self.persistence_enabled = ...
        self.first_reset_done = False
        self.tasks = []
        self.current_action_histories = []
        self.current_obs = []
        self.completed_flags = []
        # MISSING: self.pre_text_obs = []
        # MISSING: self.synchronizer = None
        # MISSING: self.current_training_step = 0
```

**Required Fix** - Modify `agent_system/environments/env_manager.py`:

**File**: `agent_system/environments/env_manager.py`
**Location**: `AlfWorldEnvironmentManager.__init__()` (lines 141-154)

```python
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
        
        # ===== ADD THESE 3 LINES FOR SYNC SUPPORT =====
        self.pre_text_obs = []              # Will be populated in reset()
        self.synchronizer = None            # Set by trainer if sync enabled
        self.current_training_step = 0      # Set by trainer during sync
```

### 8.2 Action Recording Missing in AlfWorldEnvironmentManager.step()

**Problem**: ARC-AGI records actions to synchronizer in `step()`, but ALFWorld does NOT.

**ARC-AGI** (`arc_env_manager.py` lines 191-204):
```python
def step(self, text_actions):
    ...
    # Record actions to synchronizer if enabled
    if self.synchronizer is not None:
        for i in range(len(text_actions)):
            self.synchronizer.record_action(
                env_id=i,
                text_action=executed_text_actions[i],
                action_id=actions[i],
                ...
            )
```

**ALFWorld** - Missing this entirely.

**Required Fix** - Modify `agent_system/environments/env_manager.py`:

**File**: `agent_system/environments/env_manager.py`
**Location**: `AlfWorldEnvironmentManager.step()` (after line 209, after `self.current_obs = text_obs`)

```python
def step(self, text_actions: List[str]):
    actions, valids = self.projection_f(text_actions, self.envs.get_admissible_commands)
    text_obs, image_obs, rewards, dones, infos = self.envs.step(actions)
    
    # Update action histories
    for i, action in enumerate(actions):
        self.current_action_histories[i].append(action)
    
    self.memory.store({'text_obs': self.pre_text_obs, 'action': actions})
    self.pre_text_obs = text_obs
    self.current_obs = text_obs
    
    # ===== ADD THIS BLOCK FOR SYNC SUPPORT (insert after line 209) =====
    # Record to synchronizer if enabled
    if self.synchronizer is not None:
        for i in range(len(actions)):
            # Use record_action_simple for ALFWorld (no scores)
            self.synchronizer.record_action_simple(
                env_id=i,
                action=actions[i],                    # Projected action string
                observation=text_obs[i],              # Observation after action
                step_idx=len(self.current_action_histories[i]),
                training_step=self.current_training_step
            )
            self.synchronizer.update_observation(i, text_obs[i])
        
        # Update completed flags in synchronizer
        for i, done in enumerate(dones):
            if done:
                self.synchronizer.update_completed(i, True)
    # ===== END BLOCK =====

    full_text_obs = self.build_text_obs(text_obs, self.envs.get_admissible_commands)
    # ... rest of method unchanged
```

---

## 8A. Unified evaluate_sync_policy Implementation

### 8A.1 Design: Single Synchronizer with Environment-Aware Branching

Instead of creating a separate `AlfWorldSynchronizer` class, we modify the existing `EnvironmentSynchronizer` to support both ARC-AGI and ALFWorld via conditional branching.

**Key Design Decisions**:
1. Add `env_name` parameter to `evaluate_sync_policy()`
2. Add `completed_flags` parameter for ALFWorld filtering
3. Add `current_observations` parameter for ALFWorld observation-based clustering
4. Add `group_size` parameter for ALFWorld group-level sync
5. Branch internally based on environment type
6. Raise error for unsupported environments

### 8A.2 Modified EnvironmentSynchronizer Class

**File**: `agent_system/environments/synchronizer.py`

```python
class EnvironmentSynchronizer:
    """
    Tracks action sequences and manages environment synchronization.
    
    Supports both:
    - ARC-AGI: Score-based global sync (underperformers sync to high scorers)
    - ALFWorld: Observation-based group-level sync (all envs in group sync to one target)
    """
    
    def __init__(self, num_envs: int, config, group_size: int = 1):
        """
        Initialize synchronizer for tracking and syncing environments.
        
        Args:
            num_envs: Number of parallel environments
            config: Configuration with sync parameters
            group_size: Number of environments per group (for ALFWorld)
        """
        self.num_envs = num_envs
        self.config = config
        self.group_size = group_size
        self.num_groups = num_envs // group_size if group_size > 1 else 1
        
        # Track action sequences per environment
        self._action_sequences = {i: [] for i in range(num_envs)}
        
        # Track current scores and states (ARC-AGI)
        self._current_scores = {i: 0 for i in range(num_envs)}
        self._current_states = {i: "NOT_PLAYED" for i in range(num_envs)}
        
        # Track current observations (ALFWorld)
        self._current_observations = {i: "" for i in range(num_envs)}
        
        # Track completed environments (ALFWorld)
        self._completed_flags = {i: False for i in range(num_envs)}
        
        # Track which environments were synced
        self._sync_history = []
    
    def update_observation(self, env_id: int, observation: str):
        """Update current observation for an environment (ALFWorld)."""
        self._current_observations[env_id] = observation
    
    def update_completed(self, env_id: int, completed: bool):
        """Mark environment as completed or active (ALFWorld)."""
        self._completed_flags[env_id] = completed
    
    def evaluate_sync_policy(
        self,
        env_name: str,
        sync_strategy: str = 'random',
        sync_score_gap: int = 2,
        completed_flags: Dict[int, bool] = None,
        current_observations: Dict[int, str] = None
    ) -> Dict[int, int]:
        """
        Determine which environments should be synchronized and to which targets.
        
        Args:
            env_name: Environment name ('arc-agi-3', 'alfworld', etc.)
            sync_strategy: Strategy for selecting sync targets
                - ARC-AGI: 'random', 'best_only', 'round_robin'
                - ALFWorld: 'random', 'major'
            sync_score_gap: Score difference threshold (ARC-AGI only)
            completed_flags: Dict of env_id -> completed status (ALFWorld only)
            current_observations: Dict of env_id -> observation text (ALFWorld only)
        
        Returns:
            Dict mapping {target_env_id: source_env_id}
        
        Raises:
            ValueError: If env_name is not supported
        """
        env_name_lower = env_name.lower()
        
        if 'arc' in env_name_lower or 'arc-agi' in env_name_lower:
            return self._evaluate_arc_sync_policy(
                sync_score_gap=sync_score_gap,
                sync_strategy=sync_strategy
            )
        elif 'alfworld' in env_name_lower:
            # Use instance variables if parameters not provided
            if completed_flags is None:
                completed_flags = self._completed_flags
            if current_observations is None:
                current_observations = self._current_observations
            
            return self._evaluate_alfworld_sync_policy(
                sync_strategy=sync_strategy,
                completed_flags=completed_flags,
                current_observations=current_observations
            )
        else:
            raise ValueError(
                f"Unsupported environment for sync: '{env_name}'. "
                f"Only 'arc-agi-3' and 'alfworld' are supported."
            )
    
    def _evaluate_arc_sync_policy(
        self,
        sync_score_gap: int,
        sync_strategy: str
    ) -> Dict[int, int]:
        """
        ARC-AGI sync policy: Score-based global synchronization.
        
        Underperforming environments (score < max_score - gap) sync to high performers.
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
                f"[ARC_SYNC_POLICY] Skipping sync: scores={scores}, "
                f"max_score={max_score}, high_performers={high_performers}, "
                f"underperformers={underperformers}, gap={sync_score_gap}"
            )
            return {}
        
        logger.warning(
            f"[ARC_SYNC_POLICY] Preparing sync: scores={scores}, "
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
            raise ValueError(f"Unknown sync_strategy for ARC-AGI: {sync_strategy}")
        
        logger.warning(f"[ARC_SYNC_POLICY] Sync mapping selected: {sync_mapping}")
        return sync_mapping
    
    def _evaluate_alfworld_sync_policy(
        self,
        sync_strategy: str,
        completed_flags: Dict[int, bool],
        current_observations: Dict[int, str]
    ) -> Dict[int, int]:
        """
        ALFWorld sync policy: Observation-based group-level synchronization.
        
        At end of each training step:
        - Count num_unique_states_by_obs within each group
        - Select one target environment per group based on strategy
        - Sync all other environments in group to target
        
        Strategies:
        - 'random': Randomly select 1 of 8 environments as starting point
        - 'major': Select environment with most frequent observation
        """
        from collections import Counter
        
        sync_mapping = {}
        
        for group_idx in range(self.num_groups):
            group_start = group_idx * self.group_size
            group_envs = list(range(group_start, group_start + self.group_size))
            
            # Filter out completed environments
            active_envs = [eid for eid in group_envs if not completed_flags.get(eid, False)]
            
            if len(active_envs) <= 1:
                # Nothing to sync: 0 or 1 active environments
                logger.info(
                    f"[ALFWORLD_SYNC] Group {group_idx}: Skipping sync, "
                    f"only {len(active_envs)} active envs"
                )
                continue
            
            # Get current observations for active environments
            group_obs = {env_id: current_observations.get(env_id, "") for env_id in active_envs}
            
            # Count observation frequencies for logging
            obs_counts = Counter(group_obs.values())
            num_unique = len(obs_counts)
            
            logger.info(
                f"[ALFWORLD_SYNC] Group {group_idx}: {num_unique} unique observations "
                f"among {len(active_envs)} active envs, counts={dict(obs_counts)}"
            )
            
            # Select source environment based on strategy
            if sync_strategy == 'random':
                # 7a. Randomly select one environment as starting point
                source_id = random.choice(active_envs)
                logger.info(
                    f"[ALFWORLD_SYNC] Group {group_idx}: Random selection -> env {source_id}"
                )
            
            elif sync_strategy == 'major':
                # 7b. Select environment with most frequent observation
                majority_obs, majority_count = obs_counts.most_common(1)[0]
                
                # Get all environments with majority observation
                source_candidates = [eid for eid, obs in group_obs.items() if obs == majority_obs]
                
                # Pick first one (deterministic) or could use random.choice
                source_id = source_candidates[0]
                
                logger.info(
                    f"[ALFWORLD_SYNC] Group {group_idx}: Major selection -> env {source_id} "
                    f"(observation appears {majority_count}/{len(active_envs)} times)"
                )
            
            else:
                raise ValueError(
                    f"Unknown sync_strategy for ALFWorld: '{sync_strategy}'. "
                    f"Supported: 'random', 'major'"
                )
            
            # 7c. Map all other active environments to sync to source
            for target_id in active_envs:
                if target_id != source_id:
                    sync_mapping[target_id] = source_id
        
        logger.warning(
            f"[ALFWORLD_SYNC] Total sync mapping: {len(sync_mapping)} environments "
            f"will be synchronized, mapping={sync_mapping}"
        )
        
        return sync_mapping
```

### 8A.3 Modified _execute_synchronization in ray_trainer.py

**File**: `verl/trainer/ppo/ray_trainer.py`
**Location**: `_execute_synchronization()` method (lines 1018-1049)

```python
def _execute_synchronization(self):
    """Execute environment synchronization between training steps."""
    if not hasattr(self.envs, 'synchronizer') or self.envs.synchronizer is None:
        return
    
    self.envs.current_training_step = self.global_steps
    
    # Get environment name for branching
    env_name = self.config.env.env_name
    
    # Evaluate sync policy with environment-specific parameters
    sync_mapping = self.envs.synchronizer.evaluate_sync_policy(
        env_name=env_name,
        sync_strategy=self.config.env.get('sync_strategy', 'random'),
        sync_score_gap=self.config.env.get('sync_score_gap', 2),
        # ALFWorld uses instance variables from synchronizer, passed here for clarity
        completed_flags=self.envs.synchronizer._completed_flags if hasattr(self.envs.synchronizer, '_completed_flags') else None,
        current_observations=self.envs.synchronizer._current_observations if hasattr(self.envs.synchronizer, '_current_observations') else None
    )
    
    if len(sync_mapping) == 0:
        return
    
    env_name_lower = env_name.lower()
    if 'arc' in env_name_lower:
        logger.warning(
            f"[SYNC_TRIGGER] ARC-AGI sync at step={self.global_steps}, "
            f"sync_mapping={sync_mapping}, "
            f"current_scores={self.envs.synchronizer._current_scores}"
        )
    elif 'alfworld' in env_name_lower:
        logger.warning(
            f"[SYNC_TRIGGER] ALFWorld group sync at step={self.global_steps}, "
            f"sync_mapping={sync_mapping}, "
            f"num_synced={len(sync_mapping)}"
        )
    
    import logging
    logging.info(
        f"Synchronizing {len(sync_mapping)} environments at step {self.global_steps}. "
        f"Mapping: {sync_mapping}"
    )
    
    self.envs.synchronizer.execute_sync(
        sync_mapping=sync_mapping,
        env_manager=self.envs,
        training_step=self.global_steps
    )
```

### 8A.4 Modified Synchronizer Initialization in main_ppo.py

**File**: `verl/trainer/main_ppo.py`
**Location**: Lines 188-197

```python
# Initialize synchronizer if enabled
if config.env.get('enable_sync', False):
    if not config.env.get('enable_persistence', False):
        raise ValueError("enable_sync=True requires enable_persistence=True")
    
    from agent_system.environments.synchronizer import EnvironmentSynchronizer
    num_train_envs = config.data.train_batch_size * config.env.rollout.n
    
    # Determine group_size based on environment
    env_name = config.env.env_name.lower()
    if 'alfworld' in env_name:
        group_size = config.env.rollout.n  # 8 environments per group
    else:
        group_size = 1  # ARC-AGI: no grouping (global sync)
    
    synchronizer = EnvironmentSynchronizer(
        num_envs=num_train_envs,
        config=config,
        group_size=group_size
    )
    envs.synchronizer = synchronizer
    
    print(f"Environment synchronization enabled for {num_train_envs} training environments")
    if group_size > 1:
        print(f"  Group-level sync with group_size={group_size}, num_groups={num_train_envs // group_size}")
```

---

## 8B. ALFWorld Sync Behavior Summary

### 8B.1 Correct Implementation Behavior

When `+env.enable_sync=true` is set for ALFWorld:

1. **At end of each training step** (in `_execute_synchronization`):
   - Call `evaluate_sync_policy(env_name='alfworld', sync_strategy=...)`
   - For each group of 8 environments:
     - Count `num_unique_states_by_obs` (via `Counter(current_observations)`)
     - Filter out completed environments
     - Select target based on strategy

2. **Strategy 'random'** (`env.sync_strategy='random'`):
   - Randomly pick 1 of the 8 (or fewer if some completed) environments
   - This becomes the starting state for the next training step
   - All other environments sync to this one

3. **Strategy 'major'** (`env.sync_strategy='major'`):
   - Find the observation that appears most frequently among the 8 environments
   - Pick one environment with that observation as the target
   - All other environments sync to this one

4. **Sync execution** (reuses ARC-AGI mechanism):
   - For each target in sync_mapping:
     - Reset target to initial state
     - Replay source's action sequence on target
     - Copy memory from source to target
   - Result: All environments in group start next step from identical state

### 8B.2 Example Scenario

Group 0 (envs 0-7) after a training step:
- Env 0: obs="You are in kitchen. You see apple on counter." (completed=False)
- Env 1: obs="You are in kitchen. You see apple on counter." (completed=False)
- Env 2: obs="You are in kitchen. You see apple on counter." (completed=False)
- Env 3: obs="You are in bedroom. You see a lamp." (completed=False)
- Env 4: obs="You are in bedroom. You see a lamp." (completed=False)
- Env 5: obs="You are in living room." (completed=False)
- Env 6: obs="Task completed!" (completed=True) <- SKIPPED
- Env 7: obs="You are in kitchen. You see apple on counter." (completed=False)

**With `sync_strategy='major'`**:
- Active envs: 0,1,2,3,4,5,7 (env 6 filtered out)
- Observation counts: "kitchen+apple"=4, "bedroom+lamp"=2, "living room"=1
- Majority observation: "kitchen+apple" (4 occurrences)
- Source candidates: envs 0,1,2,7
- Selected source: env 0 (first one)
- Sync mapping: {1:0, 2:0, 3:0, 4:0, 5:0, 7:0}
- After sync: envs 1,2,3,4,5,7 all have same state as env 0

**With `sync_strategy='random'`**:
- Active envs: 0,1,2,3,4,5,7
- Randomly select one, e.g., env 4
- Sync mapping: {0:4, 1:4, 2:4, 3:4, 5:4, 7:4}
- After sync: envs 0,1,2,3,5,7 all have same state as env 4

---

### 8.3 Observation Update Missing for Synchronizer

**Problem**: The proposed `evaluate_sync_policy()` uses `self._current_observations[env_id]`, but there's no code that calls `update_observation()`.

**Required Fix**: Already included in Section 8.2 above - the `step()` modification includes calls to `synchronizer.update_observation()`.

### 8.4 Completed Environment Filtering in evaluate_sync_policy()

**Problem**: The proposed `evaluate_sync_policy()` doesn't filter out completed environments.

**Issue**: If an environment completed (done=True), it shouldn't be included in sync decisions.

**Resolution**: The `_evaluate_alfworld_sync_policy()` implementation in Section 8A.2 includes proper filtering:

```python
# Filter out completed environments
active_envs = [eid for eid in group_envs if not completed_flags.get(eid, False)]

if len(active_envs) <= 1:
    # Nothing to sync: 0 or 1 active environments
    continue
```

### 8.5 Copy Action Sequences After Sync

**Problem**: After sync, the target environment's action sequence should be copied from source.

**ARC-AGI** (`synchronizer.py` line 408):
```python
self._action_sequences[target_env_id] = copy.deepcopy(source_sequence)
```

**Required Fix** - Add to `AlfWorldSynchronizer.execute_sync()`:
```python
def _synchronize_single_env(self, target_env_id, source_env_id, env_manager, training_step):
    source_sequence = copy.deepcopy(self._action_sequences[source_env_id])
    
    env_manager.reset_single_env(target_env_id)
    env_manager.memory.clear_single_env(target_env_id)
    env_manager.replay_actions_on_env(target_env_id, source_sequence)
    env_manager.copy_env_state(source_env_id, target_env_id)
    
    # CRITICAL: Copy action sequence to synchronizer
    self._action_sequences[target_env_id] = copy.deepcopy(source_sequence)
    
    # Also copy current observation
    self._current_observations[target_env_id] = self._current_observations[source_env_id]
```

### 8.6 AlfWorldWorker.completed Flag - NOT a Problem

**Original Concern**: In `AlfworldWorker.reset()` (line 159), `self.completed = False` is set only on actual reset. Concern was that sync's `reset_single_env()` might not clear this flag properly.

**Resolution**: This is NOT a problem because:

1. **Sync skips completed environments**: The `evaluate_sync_policy()` filters out environments where `_completed_flags[env_id] == True`

2. **Sync never calls reset on completed environments**: Only non-completed environments are in the sync mapping

3. **Completed environments reset naturally**: At the next training step's `envs.reset()`:
   - `skip_reset=True` is passed (persistence mode)
   - Worker checks: `skip_reset and self.first_reset_done and self.persistence_enabled and not self.completed`
   - Since `self.completed == True`, the check fails, triggering ACTUAL reset
   - `self.completed = False` is set during actual reset (line 159)

**Training Step Flow**:
```
Training Step N:
  1. reset() called
     - Completed envs: actual reset (completed cleared)
     - Non-completed envs: skip reset
  2. Rollout executes
     - Some envs complete (worker.completed = True)
  3. Train (reward, PPO update)
  4. sync() called
     - ONLY syncs non-completed envs
     - Completed envs are SKIPPED

Training Step N+1:
  1. reset() called
     - Envs that completed in Step N: actual reset (because worker.completed == True)
     - Envs that were synced: skip reset (continue from synced state)
```

**Conclusion**: No code change needed for this issue. The design correctly handles completed environments by skipping them in sync and letting them reset naturally.

---

## 9. Areas of Uncertainty

### 9.1 ALFWorld State Determinism

**Question**: Is ALFWorld deterministic? If we replay the same action sequence, do we get the same final state?

**Answer**: ALFWorld (TextWorld-based) is generally deterministic for the same game seed. Actions have deterministic effects on the game state.

**Mitigation**: Unlike ARC-AGI (which verifies score/state match), ALFWorld sync may not need strict verification since the game is deterministic.

### 9.2 Observation as State Key

**Question**: Is observation text sufficient to distinguish states?

**Answer**: For ALFWorld, observation text includes room description and visible objects. Combined with gamefile (task), this should be sufficient.

**Caveat**: Same observation in different game states is theoretically possible but rare.

### 9.3 Memory Consistency After Sync

**Question**: After syncing, will the model's memory context be correct?

**Answer**: Yes, we copy memory directly from source to target (like ARC-AGI), ensuring identical history context.

### 9.4 Completed Environments

**Question**: What if an environment completed (won or lost) before sync?

**Answer**: Completed environments are handled correctly by the natural flow:

1. **Sync skips completed environments**: The synchronizer filters them out via `_completed_flags` check in `evaluate_sync_policy()`

2. **Sync does NOT reset completed environments**: Only non-completed environments in the sync mapping will have `reset_single_env()` called

3. **Completed environments reset naturally**: At the start of the NEXT training step, `envs.reset(skip_reset=True)` is called. The worker's check `not self.completed` causes actual reset for completed environments.

**Timeline**:
```
Step N:
  reset() -> rollout -> [env completes, worker.completed=True] -> train -> sync()
                                                                              ^
                                                                              |
                                              Sync SKIPS this env (completed_flags=True)
Step N+1:
  reset() -> [completed env ACTUALLY resets because worker.completed=True]
```

**Decision**: Skip completed environments from sync mapping. The original concern about "AlfWorldWorker.completed Flag Not Cleared on Force Reset" is resolved because sync never calls reset on completed environments - they reset naturally at the start of the next training step.

### 9.5 Game Determinism After Reset (CRITICAL - BUG IDENTIFIED)

**Question**: When `AlfworldWorker.reset()` is called, does it return the SAME gamefile or a NEW random game?

**ANSWER: DIFFERENT GAME - THIS IS A BUG**

**How TextWorld gym works**:
```python
# In alfred_tw_env.py:
env_id = textworld.gym.register_games(self.game_files, ...)  # Registers ALL game files
env = textworld.gym.make(env_id)

# In AlfworldWorker.__init__():
self.env = base_env.init_env(batch_size=1)
self.env.seed(seed)  # Controls random selection order
```

**The Problem**:
1. TextWorld gym registers MULTIPLE game files from the dataset
2. `env.seed(seed)` sets the random order for game selection
3. Each `env.reset()` advances to the NEXT game in the sequence
4. Workers in the same group have the same seed, so they cycle through games in the same order
5. BUT if they've done different numbers of resets, they're on DIFFERENT games!

**Sync Bug Scenario**:
```
Training Step 1:
  - Env 0: reset 1 -> Game A, steps 10, no done
  - Env 1: reset 1 -> Game A, steps 10, done=True (completed)
  
Training Step 2 (before sync):
  - Env 0: skip reset -> still Game A (continued)
  - Env 1: actual reset -> Game B (advanced to next game!)

If we try to sync Env 0 -> Env 1:
  - reset_single_env(1) -> Game C (advances AGAIN!)
  - Replay env 0's actions on env 1 -> FAILS (wrong game!)
```

**Solution**: Store the source gamefile and load it explicitly before reset.

**Required Changes**:

1. **Add `load_game()` method to AlfworldWorker**:
```python
def load_and_reset(self, gamefile: str):
    """Load specific game file and reset."""
    # TextWorld gym has env.load(gamefile) method
    self.env.load(gamefile)
    obs, infos = self.env.reset()
    self.first_reset_done = True
    self.completed = False
    self.episode_step_count = 0
    self.last_text_obs = obs[0]
    # ... rest of reset logic
    infos['did_reset'] = [True]
    return obs, infos
```

2. **Modify `reset_single_env()` in AlfWorldEnvironmentManager**:
```python
def reset_single_env(self, env_id: int, gamefile: str = None) -> Tuple[Any, Dict]:
    """Reset a single environment to specific gamefile (for synchronization)."""
    if gamefile is not None:
        # Load specific game file for sync
        obs, info = ray.get(self.envs.workers[env_id].load_and_reset.remote(gamefile))
    else:
        # Normal reset (advances to next game)
        obs, info = ray.get(self.envs.workers[env_id].reset.remote(skip_reset=False))
    
    # ... update internal state
```

3. **Modify sync to pass source gamefile**:
```python
def _synchronize_single_env(self, target_env_id, source_env_id, env_manager, training_step):
    source_sequence = copy.deepcopy(self._action_sequences[source_env_id])
    source_gamefile = env_manager.gamefile[source_env_id]  # Get source's game
    
    # Reset target to SAME game as source
    env_manager.reset_single_env(target_env_id, gamefile=source_gamefile)
    env_manager.memory.clear_single_env(target_env_id)
    
    # Replay - now on same game, actions will work correctly
    env_manager.replay_actions_on_env(target_env_id, source_sequence)
    env_manager.copy_env_state(source_env_id, target_env_id)
```

**Verification**: After sync, check that `env_manager.gamefile[target] == env_manager.gamefile[source]`.

---

## 9A. Replay Implementation Review - Potential Bugs

This section reviews the proposed replay implementation for ALFWorld sync and identifies potential issues.

### 9A.1 Bug 1: Game File Mismatch (CRITICAL)

**Status**: Identified and fixed in Section 9.5 above.

**Issue**: `reset_single_env()` advances to next game in TextWorld sequence.
**Fix**: Use `load_and_reset(gamefile)` to explicitly load source's game file.

### 9A.2 Bug 2: Worker Step Method Signature

**Issue**: The proposed `step_single_env_with_memory()` calls:
```python
obs, scores, dones, info = ray.get(self.envs.workers[env_id].step.remote(action))
```

But `AlfworldWorker.step()` returns `(obs, scores, dones, infos)` where:
- `obs` is `[observation_text]` (list with one element)
- `scores` is `[score]` (list)
- `dones` is `[True/False]` (list)
- `infos` is dict with list values

**Current code in AlfworldWorker.step()**:
```python
def step(self, action):
    actions = [action] 
    obs, scores, dones, infos = self.env.step(actions)
    # ...
    return obs, scores, dones, infos  # obs is [text], scores is [score], etc.
```

**Fix**: The proposed code is correct - it extracts `obs[0]`, `dones[0]`, etc.

### 9A.3 Bug 3: Memory store_single Method - ALREADY EXISTS

**Issue**: The proposed code calls:
```python
self.memory.store_single(env_id, {'text_obs': self.pre_text_obs[env_id], 'action': action})
```

**Status**: ALREADY IMPLEMENTED in `SimpleMemory` (lines 59-77):
```python
def store_single(self, env_id: int, record: Dict[str, Any]):
    """
    Store a single record for a specific environment.
    Used during synchronization when replaying actions on a single environment.
    """
    if self._data is None:
        raise ValueError("Memory not initialized. Call reset() first.")
    if env_id >= len(self._data):
        raise ValueError(f"env_id {env_id} out of range (batch_size: {len(self._data)})")
    
    if self.keys is None:
        self.keys = list(record.keys())
    
    self._data[env_id].append(record)
```

**No fix needed** - method already exists and is correctly implemented.

### 9A.4 Bug 4: Action Record Structure Mismatch

**Issue**: The proposed `replay_actions_on_env()` accesses:
```python
for record in action_sequence:
    action=record.action  # Assumes ActionRecord has 'action' attribute
```

But ARC-AGI's `ActionRecord` has `text_action` not `action`:
```python
@dataclass
class ActionRecord:
    text_action: str  # <-- Named 'text_action'
    action_id: int
    action_data: Dict
    # ...
```

**Fix Options**:
1. Use `record.text_action` for ARC-AGI compatibility
2. Create ALFWorld-specific `AlfWorldActionRecord` with `action` field (proposed in doc)
3. Rename field in unified approach

**Recommended**: For unified approach, use `record.text_action` since that's what ARC-AGI uses:
```python
for record in action_sequence:
    obs, reward, done, info = self.step_single_env_with_memory(
        env_id=env_id,
        action=record.text_action,  # Use text_action
        record_to_synchronizer=False
    )
```

### 9A.5 Bug 5: gamefile Update After Sync Reset

**Issue**: After calling `reset_single_env(target, gamefile=source_gamefile)`, need to update `self.gamefile[target]`.

**Current proposed code**:
```python
def reset_single_env(self, env_id: int) -> Tuple[Any, Dict]:
    # ...
    # Update gamefile
    if 'extra.gamefile' in info[0]:
        self.gamefile[env_id] = info[0]['extra.gamefile']
```

**Fix**: This is correct IF the reset returns the correct gamefile in info. Verify the TextWorld gym returns `extra.gamefile` after `load()` + `reset()`.

### 9A.6 Bug 6: Completed Flag Not Cleared in Synchronizer

**Issue**: After sync, the synchronizer's `_completed_flags[target]` should be cleared.

**Current sync flow**:
1. `env_manager.reset_single_env(target, gamefile)` - clears `self.completed_flags[target]`
2. But `synchronizer._completed_flags[target]` is NOT cleared!

**Fix**: Add to `_synchronize_single_env()`:
```python
# Clear completed flag in synchronizer
self._completed_flags[target_env_id] = False
```

### 9A.7 Summary of Required Fixes

| Bug | Severity | Status | Fix |
|-----|----------|--------|-----|
| Game file mismatch | CRITICAL | Documented | Use `load_and_reset(gamefile)` |
| Worker step signature | LOW | OK | Already handled correctly |
| store_single missing | LOW | OK | Already implemented in SimpleMemory |
| ActionRecord field name | MEDIUM | TODO | Use `text_action` or add ALFWorld-specific record |
| gamefile update | LOW | OK | Already handled in reset |
| Completed flag in sync | MEDIUM | TODO | Clear `_completed_flags[target]` after sync |

---

## 9B. Comprehensive Bug Review and Backward Compatibility Analysis

This section documents ALL bugs identified by comparing the documentation with the actual codebase, and ensures backward compatibility with ARC-AGI-3 and other non-ALFWorld environments.

### 9B.1 Bug List from Code Simulation

| # | Bug | Location | Severity | Backward Compat Issue |
|---|-----|----------|----------|----------------------|
| 1 | `main_ppo.py` creates synchronizer without `group_size` | `main_ppo.py:195` | HIGH | Yes - new param needed |
| 2 | `evaluate_sync_policy()` called without `env_name` | `ray_trainer.py:1025-1028` | HIGH | Yes - new param needed |
| 3 | `_synchronize_single_env()` accesses ARC-AGI-only attrs | `synchronizer.py:384-398` | CRITICAL | Will crash on ALFWorld |
| 4 | `record_action()` has ARC-AGI-only params | `synchronizer.py:85-96` | HIGH | ALFWorld lacks `action_id`, `score`, etc. |
| 5 | Missing `update_observation()` method | `synchronizer.py` | HIGH | ALFWorld needs this |
| 6 | Missing `update_completed()` method | `synchronizer.py` | HIGH | ALFWorld needs this |
| 7 | Missing `clear_action_sequence()` method | `synchronizer.py` | MEDIUM | Needed for reset |
| 8 | Doc uses `record.action` but should be `record.text_action` | Documentation | LOW | Field name mismatch |
| 9 | ALFWorld lacks `reset_single_env()` method | `env_manager.py` | CRITICAL | Sync will fail |
| 10 | ALFWorld lacks `replay_actions_on_env()` method | `env_manager.py` | CRITICAL | Sync will fail |
| 11 | ALFWorld lacks `copy_env_state()` method | `env_manager.py` | HIGH | Memory copy fails |
| 12 | AlfworldEnvs lacks `reset_single_env()` | `envs.py` | CRITICAL | Worker reset fails |
| 13 | AlfworldWorker lacks `load_and_reset()` | `envs.py` | CRITICAL | Game file cycling bug |

### 9B.2 Backward Compatibility Design Principles

To ensure backward compatibility:

1. **Optional parameters with sensible defaults**: All new parameters must have default values that preserve existing behavior.

2. **Auto-detection when possible**: If `env_name` is not provided, detect it from config.

3. **Environment-agnostic interfaces**: Methods should work for any environment, with environment-specific logic encapsulated.

4. **Graceful degradation**: If ALFWorld-specific attributes are missing, skip ALFWorld-specific assertions.

### 9B.3 Fix: Backward-Compatible `EnvironmentSynchronizer.__init__()`

**Current code** (`synchronizer.py:64-83`):
```python
def __init__(self, num_envs: int, config):
    self.num_envs = num_envs
    self.config = config
    self._action_sequences = {i: [] for i in range(num_envs)}
    self._current_scores = {i: 0 for i in range(num_envs)}
    self._current_states = {i: "NOT_PLAYED" for i in range(num_envs)}
    self._sync_history = []
```

**Backward-compatible fix**:
```python
def __init__(self, num_envs: int, config, group_size: int = 1):
    """
    Initialize synchronizer for tracking and syncing environments.
    
    Args:
        num_envs: Number of parallel environments
        config: Configuration with sync parameters
        group_size: Number of environments per group (default=1 for ARC-AGI global sync)
    """
    self.num_envs = num_envs
    self.config = config
    
    # Group-level sync support (for ALFWorld)
    self.group_size = group_size
    self.num_groups = num_envs // group_size if group_size > 1 else 1
    
    # Track action sequences per environment
    self._action_sequences = {i: [] for i in range(num_envs)}
    
    # Track current scores and states (ARC-AGI)
    self._current_scores = {i: 0 for i in range(num_envs)}
    self._current_states = {i: "NOT_PLAYED" for i in range(num_envs)}
    
    # Track current observations (ALFWorld)
    self._current_observations = {i: "" for i in range(num_envs)}
    
    # Track completed environments (ALFWorld)
    self._completed_flags = {i: False for i in range(num_envs)}
    
    self._sync_history = []
```

**Key**: `group_size=1` default preserves ARC-AGI behavior (global sync).

### 9B.4 Fix: Backward-Compatible `evaluate_sync_policy()`

**Current code** (`synchronizer.py:155-159`):
```python
def evaluate_sync_policy(
    self,
    sync_score_gap: int,
    sync_strategy: str = 'random'
) -> Dict[int, int]:
```

**Backward-compatible fix**:
```python
def evaluate_sync_policy(
    self,
    sync_score_gap: int = 2,
    sync_strategy: str = 'random',
    env_name: str = None  # NEW: optional for backward compat
) -> Dict[int, int]:
    """
    Determine which environments should be synchronized and to which targets.
    
    Backward compatible: If env_name is None, uses ARC-AGI score-based policy.
    
    Args:
        sync_score_gap: Score difference threshold (ARC-AGI)
        sync_strategy: 'random', 'best_only', 'round_robin' (ARC), or 'random', 'major' (ALFWorld)
        env_name: Optional. If provided and contains 'alfworld', uses group-level sync.
                  If None, defaults to ARC-AGI behavior for backward compatibility.
    """
    # Backward compatibility: if no env_name, use ARC-AGI policy
    if env_name is None:
        return self._evaluate_arc_sync_policy(sync_score_gap, sync_strategy)
    
    env_name_lower = env_name.lower()
    
    if 'alfworld' in env_name_lower:
        return self._evaluate_alfworld_sync_policy(sync_strategy)
    else:
        # Default to ARC-AGI for any other environment
        return self._evaluate_arc_sync_policy(sync_score_gap, sync_strategy)
```

**Key**: `env_name=None` default preserves existing ARC-AGI calls.

### 9B.5 Fix: Backward-Compatible `_synchronize_single_env()`

**Problem**: Current code accesses `env_manager.current_states` and `env_manager.previous_info_list` which ALFWorld doesn't have.

**Backward-compatible fix** - Add conditional checks:
```python
def _synchronize_single_env(
    self,
    target_env_id: int,
    source_env_id: int,
    env_manager,
    training_step: int
):
    """
    Synchronize a single environment to match source environment's state.
    
    Supports both ARC-AGI and ALFWorld environments through conditional logic.
    """
    source_sequence = copy.deepcopy(self._action_sequences[source_env_id])
    source_memory_length = env_manager.memory.get_memory_length(source_env_id)
    
    # === Environment-specific state capture ===
    is_arc_agi = hasattr(env_manager, 'current_states') and hasattr(env_manager, 'previous_info_list')
    is_alfworld = hasattr(env_manager, 'gamefile') and not is_arc_agi
    
    if is_arc_agi:
        expected_score = self._current_scores[source_env_id]
        expected_state = self._current_states[source_env_id]
    elif is_alfworld:
        expected_gamefile = env_manager.gamefile[source_env_id]
        expected_observation = self._current_observations[source_env_id]
    
    # Defensive check: Ensure source sequence is not empty
    if len(source_sequence) == 0 and is_arc_agi:
        raise ValueError(
            f"Source environment {source_env_id} has empty action sequence. "
            f"Cannot sync to empty sequence."
        )
    
    score_before_sync = self._current_scores[target_env_id]
    
    # === Reset target environment ===
    if is_alfworld:
        # ALFWorld: Reset to specific gamefile to avoid game cycling bug
        env_manager.reset_single_env(target_env_id, gamefile=expected_gamefile)
    else:
        # ARC-AGI: Simple reset
        env_manager.reset_single_env(target_env_id)
    
    env_manager.memory.clear_single_env(target_env_id)
    
    # === Replay actions ===
    if is_arc_agi:
        final_score, final_state = env_manager.replay_actions_on_env(
            target_env_id, source_sequence
        )
        
        # ARC-AGI specific assertions
        assert final_score == expected_score, (
            f"API sync failed for env {target_env_id}: "
            f"expected score {expected_score}, got {final_score}"
        )
        assert final_state == expected_state, (
            f"API sync failed for env {target_env_id}: "
            f"expected state {expected_state}, got {final_state}"
        )
    elif is_alfworld:
        # ALFWorld: Replay without score verification (no intermediate scores)
        if len(source_sequence) > 0:
            env_manager.replay_actions_on_env(target_env_id, source_sequence)
    
    # === Copy memory ===
    env_manager.memory.clear_single_env(target_env_id)
    env_manager.copy_env_state(source_env_id, target_env_id)
    
    # Verify memory is identical
    memory_identical = env_manager.memory.verify_memory_identical(source_env_id, target_env_id)
    assert memory_identical, (
        f"Memory verification failed: env {target_env_id} not identical to env {source_env_id}"
    )
    
    # === Environment-specific state verification ===
    if is_arc_agi:
        target_current_state = env_manager.current_states[target_env_id]
        source_current_state = env_manager.current_states[source_env_id]
        assert target_current_state == source_current_state, (
            f"current_states mismatch: target={target_current_state}, source={source_current_state}"
        )
        
        if env_manager.previous_info_list and len(env_manager.previous_info_list) > target_env_id:
            target_info = env_manager.previous_info_list[target_env_id]
            source_info = env_manager.previous_info_list[source_env_id]
            assert target_info['score'] == source_info['score']
            assert target_info['state'] == source_info['state']
        
        self._current_scores[target_env_id] = final_score
        self._current_states[target_env_id] = final_state
    
    elif is_alfworld:
        # ALFWorld: Verify gamefile matches and update observations
        assert env_manager.gamefile[target_env_id] == expected_gamefile, (
            f"Gamefile mismatch: target={env_manager.gamefile[target_env_id]}, expected={expected_gamefile}"
        )
        self._current_observations[target_env_id] = self._current_observations[source_env_id]
        self._completed_flags[target_env_id] = False  # Clear completed flag
    
    # Copy action sequence
    self._action_sequences[target_env_id] = copy.deepcopy(source_sequence)
    
    # ... (rest of method - sync record logging)
```

### 9B.6 Fix: Add ALFWorld-Compatible `record_action()` Overload

**Problem**: Current `record_action()` requires ARC-AGI-specific parameters.

**Solution**: Add new method for ALFWorld and make original backward compatible:
```python
def record_action_simple(
    self,
    env_id: int,
    action: str,
    observation: str,
    step_idx: int,
    training_step: int
):
    """
    Record an action for ALFWorld (simplified version without scores).
    
    This is used by ALFWorld which doesn't have intermediate scores.
    """
    # Create a minimal ActionRecord-like structure
    # Reuse the existing ActionRecord with placeholder values
    action_record = ActionRecord(
        text_action=action,
        action_id=-1,  # Not used by ALFWorld
        action_data={},  # Not used by ALFWorld
        score_before=0,  # Not applicable
        score_after=0,   # Not applicable
        state_after=observation,  # Store observation in state_after field
        step_idx=step_idx,
        training_step=training_step
    )
    self._action_sequences[env_id].append(action_record)
```

### 9B.7 Fix: Backward-Compatible `main_ppo.py` Initialization

**Current code** (`main_ppo.py:188-197`):
```python
if config.env.get('enable_sync', False):
    if not config.env.get('enable_persistence', False):
        raise ValueError("enable_sync=True requires enable_persistence=True")
    
    from agent_system.environments.synchronizer import EnvironmentSynchronizer
    num_train_envs = config.data.train_batch_size * config.env.rollout.n
    synchronizer = EnvironmentSynchronizer(num_envs=num_train_envs, config=config)
    envs.synchronizer = synchronizer
```

**Backward-compatible fix**:
```python
if config.env.get('enable_sync', False):
    if not config.env.get('enable_persistence', False):
        raise ValueError("enable_sync=True requires enable_persistence=True")
    
    from agent_system.environments.synchronizer import EnvironmentSynchronizer
    num_train_envs = config.data.train_batch_size * config.env.rollout.n
    
    # Determine group_size based on environment (backward compatible)
    env_name = config.env.env_name.lower() if hasattr(config.env, 'env_name') else ''
    if 'alfworld' in env_name:
        group_size = config.env.rollout.n  # 8 environments per group
    else:
        group_size = 1  # ARC-AGI and others: global sync (no grouping)
    
    synchronizer = EnvironmentSynchronizer(
        num_envs=num_train_envs,
        config=config,
        group_size=group_size  # Default=1 maintains backward compat
    )
    envs.synchronizer = synchronizer
    
    print(f"Environment synchronization enabled for {num_train_envs} training environments")
    if group_size > 1:
        print(f"  Group-level sync with group_size={group_size}, num_groups={num_train_envs // group_size}")
```

### 9B.8 Fix: Backward-Compatible `_execute_synchronization()` in ray_trainer.py

**Current code** (`ray_trainer.py:1018-1049`):
```python
def _execute_synchronization(self):
    ...
    sync_mapping = self.envs.synchronizer.evaluate_sync_policy(
        sync_score_gap=self.config.env.get('sync_score_gap', 2),
        sync_strategy=self.config.env.get('sync_strategy', 'random')
    )
```

**Backward-compatible fix**:
```python
def _execute_synchronization(self):
    """Execute environment synchronization between training steps."""
    if not hasattr(self.envs, 'synchronizer') or self.envs.synchronizer is None:
        return
    
    self.envs.current_training_step = self.global_steps
    
    # Get env_name for policy selection (backward compatible - None uses ARC-AGI default)
    env_name = getattr(self.config.env, 'env_name', None)
    
    # Call with all parameters (env_name=None uses ARC-AGI behavior)
    sync_mapping = self.envs.synchronizer.evaluate_sync_policy(
        sync_score_gap=self.config.env.get('sync_score_gap', 2),
        sync_strategy=self.config.env.get('sync_strategy', 'random'),
        env_name=env_name  # Optional: None preserves backward compat
    )
    
    if len(sync_mapping) == 0:
        return
    
    # Environment-specific logging
    if env_name and 'alfworld' in env_name.lower():
        logger.warning(
            f"[SYNC_TRIGGER] ALFWorld group sync at step={self.global_steps}, "
            f"sync_mapping={sync_mapping}, num_synced={len(sync_mapping)}"
        )
    else:
        logger.warning(
            f"[SYNC_TRIGGER] training_step={self.global_steps}, "
            f"sync_mapping={sync_mapping}, "
            f"current_scores={self.envs.synchronizer._current_scores}"
        )
    
    self.envs.synchronizer.execute_sync(
        sync_mapping=sync_mapping,
        env_manager=self.envs,
        training_step=self.global_steps
    )
```

### 9B.9 Fix: ALFWorld `replay_actions_on_env()` Uses Correct Field Name

**Problem**: Documentation used `record.action` but should use `record.text_action`.

**Fixed implementation**:
```python
def replay_actions_on_env(self, env_id: int, action_sequence: List) -> str:
    """Replay action sequence on environment."""
    for record in action_sequence:
        obs, reward, done, info = self.step_single_env_with_memory(
            env_id=env_id,
            action=record.text_action,  # CORRECT: Use text_action field
            record_to_synchronizer=False
        )
        if done:
            break
    
    return self.current_obs[env_id]
```

### 9B.10 Execution Flow Simulation

Here is the complete execution flow with all fixes applied:

```
=== Training Start ===

1. main_ppo.py:
   - Detects env_name='alfworld/AlfredTWEnv'
   - Creates EnvironmentSynchronizer(num_envs=128, config, group_size=8)
   - Sets envs.synchronizer = synchronizer
   - Prints "Group-level sync with group_size=8, num_groups=16"

2. ray_trainer.py fit() loop:
   For each training step:
   
   a. envs.reset() called
      - AlfWorldEnvironmentManager.reset() executes
      - Initializes current_action_histories, current_obs, completed_flags
      - Updates synchronizer observations (if sync enabled)
   
   b. Rollout (vanilla_multi_turn_loop)
      - Model generates actions
      - envs.step(text_actions) called
      - AlfWorldEnvironmentManager.step() executes:
        * Projects actions
        * Calls envs.step()
        * Updates action histories
        * Records to synchronizer: synchronizer.record_action_simple(...)
        * Updates synchronizer observations
        * Marks completed environments
   
   c. PPO training update
   
   d. _execute_synchronization() called (if enabled):
      - Gets env_name from config
      - Calls evaluate_sync_policy(env_name='alfworld/...')
      - _evaluate_alfworld_sync_policy() returns group-level mapping
      - For each (target, source) pair:
        * _synchronize_single_env() executes:
          - Detects is_alfworld=True
          - Gets source_gamefile
          - Calls reset_single_env(target, gamefile=source_gamefile)
          - Replays source actions on target
          - Copies memory from source to target
          - Verifies gamefile matches
          - Updates synchronizer state
      
   e. Next step begins with all groups synced
```

### 9B.11 Summary of All Required Changes

| File | Change | Backward Compatible |
|------|--------|---------------------|
| `synchronizer.py` | Add `group_size=1` param to `__init__()` | Yes (default=1) |
| `synchronizer.py` | Add `env_name=None` param to `evaluate_sync_policy()` | Yes (None=ARC-AGI) |
| `synchronizer.py` | Add `_evaluate_alfworld_sync_policy()` method | Yes (new method) |
| `synchronizer.py` | Add conditional logic in `_synchronize_single_env()` | Yes (detects env type) |
| `synchronizer.py` | Add `update_observation()`, `update_completed()`, `clear_action_sequence()` | Yes (new methods) |
| `synchronizer.py` | Add `record_action_simple()` for ALFWorld | Yes (new method) |
| `main_ppo.py` | Pass `group_size` to synchronizer (auto-detected) | Yes (default=1) |
| `ray_trainer.py` | Pass `env_name` to `evaluate_sync_policy()` | Yes (None=ARC-AGI) |
| `env_manager.py` | Add sync attributes to AlfWorldEnvironmentManager | Yes (new attrs) |
| `env_manager.py` | Add sync recording to `step()` | Yes (conditional) |
| `env_manager.py` | Add single-env methods for ALFWorld | Yes (new methods) |
| `envs.py` | Add `load_and_reset()` to AlfworldWorker | Yes (new method) |
| `envs.py` | Add `reset_single_env()`, `step_single_env()` to AlfworldEnvs | Yes (new methods) |

---

## 10. Summary of Changes (Unified Approach)

### 10.1 Files to Modify

| File | Changes |
|------|---------|
| `agent_system/environments/synchronizer.py` | Extend existing `EnvironmentSynchronizer` with ALFWorld support |
| `agent_system/environments/env_manager.py` | Add sync support to `AlfWorldEnvironmentManager` |
| `agent_system/environments/env_package/alfworld/envs.py` | Add single-env methods to `AlfworldEnvs` |
| `verl/trainer/main_ppo.py` | Pass `group_size` to synchronizer initialization |
| `verl/trainer/ppo/ray_trainer.py` | Pass `env_name` to `evaluate_sync_policy()` |

### 10.2 Detailed Change List for synchronizer.py

**EnvironmentSynchronizer class modifications**:

1. **`__init__()` - Add new parameters and tracking**:
```python
def __init__(self, num_envs: int, config, group_size: int = 1):
    ...
    self.group_size = group_size
    self.num_groups = num_envs // group_size if group_size > 1 else 1
    self._current_observations = {i: "" for i in range(num_envs)}
    self._completed_flags = {i: False for i in range(num_envs)}
```

2. **Add new methods**:
   - `update_observation(env_id, observation)` - ~3 lines
   - `update_completed(env_id, completed)` - ~3 lines

3. **Modify `evaluate_sync_policy()` signature**:
```python
def evaluate_sync_policy(
    self,
    env_name: str,                           # NEW: required
    sync_strategy: str = 'random',
    sync_score_gap: int = 2,
    completed_flags: Dict[int, bool] = None, # NEW: optional
    current_observations: Dict[int, str] = None  # NEW: optional
) -> Dict[int, int]:
```

4. **Add internal branch methods**:
   - `_evaluate_arc_sync_policy()` - ~40 lines (extract existing logic)
   - `_evaluate_alfworld_sync_policy()` - ~60 lines (new logic)

### 10.3 Detailed Change List for env_manager.py

**AlfWorldEnvironmentManager class modifications**:

1. **`__init__()` - Add 3 new attributes** (after line 154):
```python
self.pre_text_obs = []              # Line ~155
self.synchronizer = None            # Line ~156  
self.current_training_step = 0      # Line ~157
```

2. **`step()` - Add sync recording block** (after line 209):
```python
# Record to synchronizer if enabled
if self.synchronizer is not None:
    for i in range(len(actions)):
        self.synchronizer.record_action(
            env_id=i,
            action=actions[i],
            observation=text_obs[i],
            step_idx=len(self.current_action_histories[i]),
            training_step=self.current_training_step
        )
        self.synchronizer.update_observation(i, text_obs[i])
    
    for i, done in enumerate(dones):
        if done:
            self.synchronizer.update_completed(i, True)
```

3. **Add 4 new methods**:
   - `reset_single_env(env_id)` - ~20 lines
   - `step_single_env_with_memory(env_id, action, record_to_synchronizer)` - ~30 lines
   - `replay_actions_on_env(env_id, action_sequence)` - ~10 lines
   - `copy_env_state(source_env_id, target_env_id)` - ~10 lines

### 10.4 Detailed Change List for envs.py

**AlfworldEnvs class modifications**:

1. **Add 2 new methods**:
   - `reset_single_env(env_id)` - ~15 lines
   - `step_single_env(env_id, action)` - ~15 lines

### 10.5 Estimated Lines of Code

| File | Lines Added/Modified | Backward Compatible |
|------|---------------------|---------------------|
| `synchronizer.py` - `__init__()` | ~15 lines | Yes (default params) |
| `synchronizer.py` - new methods | ~40 lines | Yes (additive) |
| `synchronizer.py` - `evaluate_sync_policy()` | ~20 lines | Yes (optional param) |
| `synchronizer.py` - `_evaluate_alfworld_sync_policy()` | ~50 lines | Yes (new method) |
| `synchronizer.py` - `_synchronize_single_env()` | ~40 lines | Yes (conditional) |
| `env_manager.py` - `AlfWorldEnvironmentManager.__init__()` | ~5 lines | Yes (additive) |
| `env_manager.py` - `AlfWorldEnvironmentManager.step()` | ~15 lines | Yes (conditional) |
| `env_manager.py` - new single-env methods | ~80 lines | Yes (additive) |
| `envs.py` - `AlfworldWorker.load_and_reset()` | ~25 lines | Yes (additive) |
| `envs.py` - `AlfworldEnvs.reset_single_env()` | ~15 lines | Yes (additive) |
| `envs.py` - `AlfworldEnvs.step_single_env()` | ~15 lines | Yes (additive) |
| `main_ppo.py` | ~10 lines | Yes (conditional) |
| `ray_trainer.py` | ~10 lines | Yes (optional param) |
| **Total** | **~340 lines** | **All backward compatible** |

**Note**: No new file needed. The unified approach extends the existing `EnvironmentSynchronizer` class with conditional branching based on `env_name`. All changes are backward compatible with default parameters that preserve existing ARC-AGI behavior.

---

## 11. Configuration Example

```yaml
# Training with ALFWorld group sync
env:
  env_name: 'alfworld/AlfredTWEnv'
  enable_persistence: true
  enable_sync: true
  sync_strategy: 'major'       # or 'random'
  sync_frequency: 1            # Every training step
  rollout:
    n: 8                       # 8 envs per group

data:
  train_batch_size: 16         # 16 groups = 128 total envs
```

---

## 12. Implementation Checklist (Updated - Unified Approach with Backward Compatibility)

### Phase 0: Pre-Implementation Verification

- [ ] Verify ARC-AGI sync still works with no code changes (baseline test)
- [ ] Document current ARC-AGI sync behavior for regression testing

### Phase 1: Modify EnvironmentSynchronizer (Backward Compatible)

**File**: `agent_system/environments/synchronizer.py`

- [ ] Modify `__init__()` signature (BACKWARD COMPATIBLE):
  - [ ] Add `group_size: int = 1` parameter (default=1 for ARC-AGI)
  - [ ] Add `self.group_size = group_size`
  - [ ] Add `self.num_groups = num_envs // group_size if group_size > 1 else 1`
  - [ ] Add `self._current_observations = {i: "" for i in range(num_envs)}`
  - [ ] Add `self._completed_flags = {i: False for i in range(num_envs)}`
- [ ] Add new methods (NO breaking changes):
  - [ ] `update_observation(env_id, observation)` 
  - [ ] `update_completed(env_id, completed)`
  - [ ] `clear_action_sequence(env_id)`
  - [ ] `record_action_simple(env_id, action, observation, step_idx, training_step)` (for ALFWorld)
- [ ] Modify `evaluate_sync_policy()` (BACKWARD COMPATIBLE):
  - [ ] Add `env_name: str = None` parameter (default=None uses ARC-AGI)
  - [ ] Keep existing params with same defaults: `sync_score_gap: int = 2, sync_strategy: str = 'random'`
  - [ ] Add conditional: `if env_name is None: return self._evaluate_arc_sync_policy(...)`
  - [ ] Add: `if 'alfworld' in env_name.lower(): return self._evaluate_alfworld_sync_policy(...)`
  - [ ] Default: `return self._evaluate_arc_sync_policy(...)` for any other env
- [ ] Refactor existing ARC-AGI logic into `_evaluate_arc_sync_policy()` (NO behavior change)
- [ ] Add `_evaluate_alfworld_sync_policy()` (NEW logic for ALFWorld)
- [ ] Modify `_synchronize_single_env()` (BACKWARD COMPATIBLE):
  - [ ] Add detection: `is_arc_agi = hasattr(env_manager, 'current_states')`
  - [ ] Add detection: `is_alfworld = hasattr(env_manager, 'gamefile')`
  - [ ] Wrap ARC-AGI assertions in `if is_arc_agi:` blocks
  - [ ] Add ALFWorld-specific logic in `if is_alfworld:` blocks
  - [ ] ALFWorld: Pass `gamefile` to `reset_single_env()`
  - [ ] ALFWorld: Update `_current_observations` and `_completed_flags`
- [ ] **TEST**: Verify ARC-AGI sync still works after changes

### Phase 2: Modify Trainer Integration (Backward Compatible)

**File**: `verl/trainer/main_ppo.py`

- [ ] Modify synchronizer initialization (BACKWARD COMPATIBLE):
  - [ ] Add env detection: `env_name = config.env.env_name.lower() if hasattr(config.env, 'env_name') else ''`
  - [ ] Add: `group_size = config.env.rollout.n if 'alfworld' in env_name else 1`
  - [ ] Pass `group_size=group_size` to `EnvironmentSynchronizer()` (default=1 preserves ARC-AGI)

**File**: `verl/trainer/ppo/ray_trainer.py`

- [ ] Modify `_execute_synchronization()` (BACKWARD COMPATIBLE):
  - [ ] Add: `env_name = getattr(self.config.env, 'env_name', None)`
  - [ ] Pass `env_name=env_name` to `evaluate_sync_policy()` (None uses ARC-AGI default)
  - [ ] Add env-specific logging (conditional)
- [ ] **TEST**: Verify ARC-AGI sync still works after changes

### Phase 3: Modify AlfWorldEnvironmentManager

**File**: `agent_system/environments/env_manager.py`

- [ ] Add attributes to `__init__()` (after line 154):
  - [ ] `self.synchronizer = None`
  - [ ] `self.current_training_step = 0`
  - [ ] Note: `self.pre_text_obs` already initialized in `reset()`
- [ ] Add sync recording block to `step()` method (after line 209):
  - [ ] Check: `if self.synchronizer is not None:`
  - [ ] Call: `self.synchronizer.record_action_simple(i, actions[i], text_obs[i], len(self.current_action_histories[i]), self.current_training_step)`
  - [ ] Call: `self.synchronizer.update_observation(i, text_obs[i])`
  - [ ] In done loop: `self.synchronizer.update_completed(i, True)`
- [ ] Implement `reset_single_env(env_id, gamefile=None)` method:
  - [ ] Call `self.envs.reset_single_env(env_id, gamefile=gamefile)`
  - [ ] Update all internal state for that env
  - [ ] Update synchronizer if present
- [ ] Implement `step_single_env_with_memory(env_id, action, record_to_synchronizer=True)`:
  - [ ] Call single worker step
  - [ ] Store to memory via `store_single()`
  - [ ] Update internal state
  - [ ] Optionally record to synchronizer
- [ ] Implement `replay_actions_on_env(env_id, action_sequence)`:
  - [ ] Loop through action_sequence
  - [ ] Use `record.text_action` (NOT `record.action`)
  - [ ] Call `step_single_env_with_memory(record_to_synchronizer=False)`
  - [ ] Return final observation
- [ ] Implement `copy_env_state(source_env_id, target_env_id)`:
  - [ ] Call `self.memory.copy_memory(source_env_id, target_env_id)`
  - [ ] Copy `current_action_histories`
  - [ ] Copy `current_obs`, `pre_text_obs`, `completed_flags`

### Phase 4: Modify AlfworldWorker and AlfworldEnvs (low-level)

**File**: `agent_system/environments/env_package/alfworld/envs.py`

- [ ] Add `load_and_reset(gamefile)` method to `AlfworldWorker` class (after line 175):
  - [ ] Call `self.env.load(gamefile)` to load specific game
  - [ ] Call `self.env.reset()` to reset the loaded game
  - [ ] Update internal state (`completed=False`, `episode_step_count=0`, etc.)
  - [ ] Return same format as `reset()`
- [ ] Implement `reset_single_env(env_id, gamefile=None)` method in `AlfworldEnvs` class:
  - [ ] If `gamefile is not None`: call `workers[env_id].load_and_reset.remote(gamefile)`
  - [ ] Otherwise: call `workers[env_id].reset.remote(skip_reset=False)`
  - [ ] Flatten info and update `prev_admissible_commands`
- [ ] Implement `step_single_env(env_id, action)` method in `AlfworldEnvs` class:
  - [ ] Call single worker step
  - [ ] Flatten info and update `prev_admissible_commands`
  - [ ] Compute reward

### Phase 5: Integration Testing

- [ ] **Regression Test**: Run ARC-AGI training with sync enabled - verify no changes
- [ ] **ALFWorld Basic Test**: Run with `enable_sync=false` - verify training works
- [ ] **ALFWorld Sync Test (Random)**: Run with `enable_sync=true, sync_strategy=random`
  - [ ] Verify sync occurs at end of each step
  - [ ] Verify all envs in group have same state after sync
- [ ] **ALFWorld Sync Test (Major)**: Run with `enable_sync=true, sync_strategy=major`
  - [ ] Verify majority observation selection works
- [ ] **Gamefile Test**: Verify `load_and_reset()` returns correct gamefile in info
- [ ] **Memory Test**: Verify memory identical after sync
- [ ] **Edge Cases**:
  - [ ] All envs in group completed - verify no sync
  - [ ] Only 1 active env in group - verify no sync
  - [ ] Empty action sequence - verify handled gracefully

### Phase 6: Monitoring and Validation

- [ ] Add wandb logging for sync events:
  - [ ] `sync/num_envs_synced`
  - [ ] `sync/num_groups_synced`
  - [ ] `sync/avg_actions_replayed`
- [ ] Monitor for memory leaks in action sequences
- [ ] Monitor sync latency

---

## 12A. Remaining Areas of Uncertainty

### 12A.1 TextWorld `env.load(gamefile)` Behavior

**Uncertainty**: The documentation assumes `env.load(gamefile)` works on TextWorld gym environments, based on the wrapper code in `alfred_tw_env.py`:
```python
class AlfredInfos(textworld.core.Wrapper):
    def load(self, *args, **kwargs):
        super().load(*args, **kwargs)
        self._gamefile = args[0]
```

**Risk**: The underlying TextWorld gym environment may not support calling `load()` to switch games mid-session.

**Mitigation**: Need to verify:
1. Does `env.load(gamefile)` work on an already-initialized environment?
2. Does `env.reset()` after `load()` return the loaded game?
3. Are there any side effects or state leaks?

**Test Required**: Create a minimal test that calls `env.load()` + `env.reset()` and verifies the correct game is loaded.

### 12A.2 Action Determinism in ALFWorld Replay

**Uncertainty**: ALFWorld uses action projection (`self.projection_f`) which might not be deterministic if the projection depends on environment state.

**Risk**: During replay, if we re-project actions, we might get different results than the original execution.

**Current Solution**: Store the projected action (string) and replay that exact string. TextWorld should accept it.

**Mitigation**: Verify that replaying the exact same action string on the same game state produces identical results.

### 12A.3 Memory Consistency After Forced Reset

**Uncertainty**: When `max_steps_per_env` triggers a forced reset, the `completed=True` flag is set. But during sync:
- Sync skips completed environments
- Completed environments will reset at next training step

**Risk**: If timing is wrong, a completed environment might be synced before its natural reset.

**Resolution**: The current design handles this correctly - `evaluate_sync_policy()` filters out `completed_flags[i] == True`. Completed environments are NEVER included in sync mapping.

### 12A.4 Race Conditions in Ray Actors

**Uncertainty**: ALFWorld workers are Ray actors. During sync:
1. We call `worker.load_and_reset.remote(gamefile)`
2. Then `worker.step.remote(action)` multiple times

**Risk**: Ray remote calls are asynchronous. There might be race conditions.

**Mitigation**: Current implementation uses `ray.get()` to block after each call, ensuring sequential execution. This is correct but may be slow.

### 12A.5 `copy_env_state` Memory vs Action History

**Uncertainty**: After sync, we copy:
1. Memory (via `memory.copy_memory()`)
2. Action histories (via list copy)
3. Current observations

**Question**: Is there any other state that needs to be copied?

**Potential missed state**:
- `tasks[i]` - the task description (should be same for same group)
- `gamefile[i]` - updated during reset

**Resolution**: These should be identical since we reset to the same gamefile.

---

## 13. Potential Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| ALFWorld reset gives different game | CRITICAL - sync breaks | Verify before implementing |
| Observation not unique for state | Medium - wrong sync | Include action history in state key |
| Worker state corruption | High - silent errors | Add verification after replay |
| Memory leak in action sequences | Medium - OOM | Implement `clear_old_sequences()` |

---

## 14. Testing Verification Points

After sync, verify these conditions:

1. **Memory identical**: `env_manager.memory.verify_memory_identical(source, target) == True`
2. **Action history identical**: `current_action_histories[target] == current_action_histories[source]`
3. **Observation identical**: `current_obs[target] == current_obs[source]`
4. **Synchronizer state identical**: `_action_sequences[target] == _action_sequences[source]`

