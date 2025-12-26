# Fast Parallel Sync Implementation for ALFWorld GRPO

## Document Status

| Field | Value |
|-------|-------|
| Created | 2024-12-26 |
| Status | Design Document - Pending Review |
| Target Files | `synchronizer.py`, `envs.py`, `env_manager.py` |

---

## 1. Problem Statement

### Current Behavior (SLOW)

When syncing 7 environments to 1 source environment, the current implementation is **sequential**:

```
For each target_env in [env1, env2, ..., env7]:
    1. reset_single_env(target_env, gamefile)   # Blocking ray.get()
    2. For each action in source_action_sequence:
           step_single_env(target_env, action)  # Blocking ray.get()
    3. copy_memory(source, target)              # In-process, fast
```

### Time Complexity Analysis

For N=7 target environments, each with M actions to replay:

| Operation | Calls | Type | Est. Latency |
|-----------|-------|------|--------------|
| Reset | 7 | Sequential blocking RPC | 7 x 30ms = 210ms |
| Action replay | 7 x M | Sequential blocking RPC | 7 x M x 20ms |
| Memory copy | 7 | In-process | ~0ms |

**Example: M=10 actions per env**
- Reset: 210ms
- Replay: 7 x 10 x 20ms = 1400ms
- **Total: ~1.6 seconds per sync cycle**

With M=25 actions: **Total: ~3.7 seconds per sync cycle**

---

## 2. Proposed Solution: Parallel Sync

### Design Principle

**Fire all Ray futures first, then collect results in batch.**

Ray supports parallel execution by:
1. Calling `.remote()` on multiple actors (non-blocking, returns futures)
2. Calling `ray.get([future1, future2, ..., futureN])` to wait for all at once

### New Time Complexity

| Operation | Calls | Type | Est. Latency |
|-----------|-------|------|--------------|
| Reset | 7 (parallel) | Batch RPC | max(30ms) = 30ms |
| Action replay | 7 x M (parallel across envs) | Batch RPC per step | M x 20ms |
| Memory copy | 7 | In-process | ~0ms |

**Example: M=10 actions per env**
- Reset: 30ms (parallel)
- Replay: 10 x 20ms = 200ms (parallel across 7 envs per step)
- **Total: ~230ms per sync cycle**

**Speedup: ~7x for N=7 targets**

---

## 3. Simplified Implementation (Recommended)

Since the parallel pattern already exists in `envs.py`, the simplest fix is to:

1. **Keep existing `step_single_env_async()` pattern** (just separate the `.remote()` from `ray.get()`)
2. **Add batch collection methods** to wait for multiple futures at once

### 3.1 Minimal Changes to `envs.py`

```python
# Add two new methods (non-breaking, additive)

def reset_envs_batch(self, env_ids: List[int], gamefiles: List[str] = None):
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
    
    # Wait for ALL futures at once (parallel)
    ray_futures = [f for _, f in futures]
    results = ray.get(ray_futures)
    
    # Build result dict
    result_dict = {}
    for idx, (env_id, _) in enumerate(futures):
        obs, info = results[idx]
        for k in info.keys():
            info[k] = info[k][0]
        self.prev_admissible_commands[env_id] = info['admissible_commands']
        result_dict[env_id] = (obs[0], info)
    
    return result_dict

def step_envs_batch(self, env_actions: Dict[int, str]):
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
    
    # Wait for ALL futures at once (parallel)
    ray_futures = [f for _, f in futures]
    results = ray.get(ray_futures)
    
    # Build result dict
    result_dict = {}
    for idx, (env_id, _) in enumerate(futures):
        obs, scores, dones, info = results[idx]
        for k in info.keys():
            info[k] = info[k][0]
        self.prev_admissible_commands[env_id] = info['admissible_commands']
        reward = compute_reward(info, self.multi_modal)
        result_dict[env_id] = (obs[0], reward, dones[0], info)
    
    return result_dict
```

### 3.2 Minimal Changes to `env_manager.py`

```python
def reset_envs_parallel(self, env_ids: List[int], gamefile: str = None):
    """Reset multiple environments to same gamefile in parallel."""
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

def replay_actions_parallel(self, env_ids: List[int], action_sequence):
    """Replay action sequence on multiple environments in parallel."""
    active_envs = set(env_ids)
    
    for record in action_sequence:
        if not active_envs:
            break
        
        # Build action dict for active envs only
        env_actions = {env_id: record.text_action for env_id in active_envs}
        
        # Step all active envs in parallel
        results = self.envs.step_envs_batch(env_actions)
        
        # Update state and track done envs
        done_envs = []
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
                done_envs.append(env_id)
        
        # Remove done envs from active set
        for env_id in done_envs:
            active_envs.discard(env_id)
```

### 3.3 Minimal Changes to `synchronizer.py`

```python
# In ALFWorldSynchronizer class, add new parallel method:

def _synchronize_envs_parallel(
    self,
    target_env_ids: List[int],
    source_env_id: int,
    env_manager,
    training_step: int
):
    """Sync multiple targets to one source in parallel."""
    source_sequence = copy.deepcopy(self._action_sequences[source_env_id])
    expected_gamefile = env_manager.gamefile[source_env_id]
    
    logger.info(f"Parallel sync: {len(target_env_ids)} targets to source {source_env_id}")
    
    # Phase 1: Parallel reset
    env_manager.reset_envs_parallel(target_env_ids, gamefile=expected_gamefile)
    
    for target_id in target_env_ids:
        env_manager.memory.clear_single_env(target_id)
    
    # Phase 2: Parallel action replay
    if len(source_sequence) > 0:
        env_manager.replay_actions_parallel(target_env_ids, source_sequence)
    
    # Phase 3: Copy state (fast, in-process)
    for target_id in target_env_ids:
        env_manager.memory.clear_single_env(target_id)
        env_manager.copy_env_state(source_env_id, target_id)
        
        # Update synchronizer state
        self._current_observations[target_id] = self._current_observations[source_env_id]
        self._completed_flags[target_id] = False
        self._action_sequences[target_id] = copy.deepcopy(source_sequence)

# Modify execute_sync to use parallel when possible:

def execute_sync(self, sync_mapping, env_manager, training_step):
    """Execute sync - uses parallel for groups with same source."""
    if len(sync_mapping) == 0:
        return
    
    start_time = time.time()
    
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
    
    logger.info(f"Parallel sync complete: {len(sync_mapping)} envs in {time.time()-start_time:.1f}s")
```

---

## 4. Detailed Implementation Reference

This section contains the full method signatures from Section 3, with additional context.

### 4.1 File: `synchronizer.py`

#### Current Code (Sequential)

```python
# Location: EnvironmentSynchronizerBase.execute_sync() - lines 136-177

def execute_sync(
    self,
    sync_mapping: Dict[int, int],
    env_manager,
    training_step: int
):
    for i, (target_id, source_id) in enumerate(sync_mapping.items()):
        self._synchronize_single_env(
            target_env_id=target_id,
            source_env_id=source_id,
            env_manager=env_manager,
            training_step=training_step
        )
```

#### Proposed Code (Parallel)

```python
def execute_sync(
    self,
    sync_mapping: Dict[int, int],
    env_manager,
    training_step: int
):
    """
    Execute synchronization for all mapped environments IN PARALLEL.
    """
    start_time = time.time()
    
    if len(sync_mapping) == 0:
        return
    
    logger.info(f"Starting PARALLEL synchronization of {len(sync_mapping)} environments")
    
    # Group by source to handle action sequences correctly
    source_to_targets = {}
    for target_id, source_id in sync_mapping.items():
        if source_id not in source_to_targets:
            source_to_targets[source_id] = []
        source_to_targets[source_id].append(target_id)
    
    # For each source, sync all its targets in parallel
    for source_id, target_ids in source_to_targets.items():
        source_sequence = copy.deepcopy(self._action_sequences[source_id])
        
        # Parallel sync all targets to this source
        self._synchronize_envs_parallel(
            target_env_ids=target_ids,
            source_env_id=source_id,
            source_sequence=source_sequence,
            env_manager=env_manager,
            training_step=training_step
        )
    
    total_time = time.time() - start_time
    logger.info(f"PARALLEL sync complete: {len(sync_mapping)} environments in {total_time:.1f}s")
```

#### New Method: `_synchronize_envs_parallel`

```python
def _synchronize_envs_parallel(
    self,
    target_env_ids: List[int],
    source_env_id: int,
    source_sequence: List[ActionRecord],
    env_manager,
    training_step: int
):
    """
    Synchronize multiple target environments to one source IN PARALLEL.
    
    Steps:
    1. Fire reset futures for all targets (parallel)
    2. Wait for all resets
    3. For each action in sequence:
        - Fire step futures for all targets (parallel)
        - Wait for all steps
    4. Copy memory and update state for all targets
    """
    # Phase 1: Parallel reset
    expected_gamefile = env_manager.gamefile[source_env_id]
    env_manager.reset_envs_parallel(target_env_ids, gamefile=expected_gamefile)
    
    # Clear memory for all targets
    for target_id in target_env_ids:
        env_manager.memory.clear_single_env(target_id)
    
    # Phase 2: Parallel action replay (step-by-step, but parallel across envs)
    if len(source_sequence) > 0:
        env_manager.replay_actions_parallel(target_env_ids, source_sequence)
    
    # Phase 3: Copy state and update synchronizer (in-process, fast)
    for target_id in target_env_ids:
        env_manager.memory.clear_single_env(target_id)
        env_manager.copy_env_state(source_env_id, target_id)
        
        # Update synchronizer state
        self._update_target_state_after_sync(
            target_id, source_env_id, source_sequence
        )
    
    logger.info(
        f"Parallel sync: {len(target_env_ids)} targets synced to source {source_env_id}, "
        f"actions={len(source_sequence)}"
    )

def _update_target_state_after_sync(
    self,
    target_id: int,
    source_id: int,
    source_sequence: List[ActionRecord]
):
    """Update synchronizer internal state after sync."""
    # For ALFWorldSynchronizer
    if hasattr(self, '_current_observations'):
        self._current_observations[target_id] = self._current_observations[source_id]
    if hasattr(self, '_completed_flags'):
        self._completed_flags[target_id] = False
    
    self._action_sequences[target_id] = copy.deepcopy(source_sequence)
```

---

### 4.2 File: `env_manager.py` (AlfWorldEnvironmentManager)

#### New Method: `reset_envs_parallel`

```python
def reset_envs_parallel(self, env_ids: List[int], gamefile: str = None):
    """
    Reset multiple environments in parallel.
    
    Args:
        env_ids: List of environment indices to reset
        gamefile: Optional gamefile to load (same for all)
    """
    # Fire all reset futures (non-blocking)
    futures = []
    for env_id in env_ids:
        future = self.envs.reset_single_env_async(env_id, gamefile=gamefile)
        futures.append((env_id, future))
    
    # Wait for all resets to complete (parallel)
    results = self.envs.collect_reset_results(futures)
    
    # Update local state for each env
    for env_id, (obs, info) in results.items():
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
```

#### New Method: `replay_actions_parallel`

```python
def replay_actions_parallel(
    self,
    env_ids: List[int],
    action_sequence: List[ActionRecord]
):
    """
    Replay action sequence on multiple environments in parallel.
    
    Each environment replays the same action sequence.
    Actions within each env are sequential, but across envs they are parallel.
    
    Args:
        env_ids: List of environment indices
        action_sequence: Action sequence to replay (same for all envs)
    """
    # Track which envs are still active (not done)
    active_env_ids = set(env_ids)
    
    for action_idx, record in enumerate(action_sequence):
        if not active_env_ids:
            break
        
        # Fire step futures for all active envs (parallel)
        futures = []
        for env_id in active_env_ids:
            future = self.envs.step_single_env_async(env_id, record.text_action)
            futures.append((env_id, future))
        
        # Wait for all steps to complete (parallel)
        results = self.envs.collect_step_results(futures)
        
        # Process results and update state
        newly_done = []
        for env_id, (obs, reward, done, info) in results.items():
            # Update env manager state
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
        
        # Remove done envs from active set
        for env_id in newly_done:
            active_env_ids.discard(env_id)
```

---

### 4.3 File: `envs.py` (AlfworldEnvs)

#### New Async Methods

```python
def reset_single_env_async(self, env_id: int, gamefile: str = None):
    """
    Fire reset for a single worker, return future (non-blocking).
    
    Returns:
        Ray ObjectRef (future)
    """
    if gamefile is not None:
        future = self.workers[env_id].load_and_reset.remote(gamefile)
    else:
        future = self.workers[env_id].reset.remote(skip_reset=False)
    return future

def step_single_env_async(self, env_id: int, action: str):
    """
    Fire step for a single worker, return future (non-blocking).
    
    Returns:
        Ray ObjectRef (future)
    """
    future = self.workers[env_id].step.remote(action)
    return future

def collect_reset_results(self, futures: List[Tuple[int, Any]]) -> Dict[int, Tuple]:
    """
    Collect results from multiple reset futures.
    
    Args:
        futures: List of (env_id, future) tuples
    
    Returns:
        Dict mapping env_id to (obs, info) tuples
    """
    import ray
    
    env_ids = [env_id for env_id, _ in futures]
    ray_futures = [future for _, future in futures]
    
    # Wait for all futures in parallel
    results = ray.get(ray_futures)
    
    # Build result dict
    result_dict = {}
    for i, (env_id, _) in enumerate(futures):
        obs, info = results[i]
        # Flatten info
        for k in info.keys():
            info[k] = info[k][0]
        self.prev_admissible_commands[env_id] = info['admissible_commands']
        result_dict[env_id] = (obs[0], info)
    
    return result_dict

def collect_step_results(self, futures: List[Tuple[int, Any]]) -> Dict[int, Tuple]:
    """
    Collect results from multiple step futures.
    
    Args:
        futures: List of (env_id, future) tuples
    
    Returns:
        Dict mapping env_id to (obs, reward, done, info) tuples
    """
    import ray
    
    ray_futures = [future for _, future in futures]
    
    # Wait for all futures in parallel
    results = ray.get(ray_futures)
    
    # Build result dict
    result_dict = {}
    for i, (env_id, _) in enumerate(futures):
        obs, scores, dones, info = results[i]
        # Flatten info
        for k in info.keys():
            info[k] = info[k][0]
        self.prev_admissible_commands[env_id] = info['admissible_commands']
        reward = compute_reward(info, self.multi_modal)
        result_dict[env_id] = (obs[0], reward, dones[0], info)
    
    return result_dict
```

---

## 5. Call Flow Diagram

### Before (Sequential)

```
ray_trainer.fit()
    |
    v
_execute_synchronization()
    |
    v
synchronizer.execute_sync(mapping={1:0, 2:0, 3:0, 4:0, 5:0, 6:0, 7:0})
    |
    +-- for target_id in [1,2,3,4,5,6,7]:    (SEQUENTIAL LOOP)
    |       |
    |       +-- _synchronize_single_env(target=1, source=0)
    |       |       |-- reset_single_env(1)      <- ray.get() BLOCKS
    |       |       |-- step(action_0)           <- ray.get() BLOCKS
    |       |       |-- step(action_1)           <- ray.get() BLOCKS
    |       |       |-- ...
    |       |       +-- copy_memory()
    |       |
    |       +-- _synchronize_single_env(target=2, source=0)
    |       |       |-- reset_single_env(2)      <- ray.get() BLOCKS
    |       |       |-- ...
    |       |
    |       ... (repeat for 3,4,5,6,7)
```

### After (Parallel)

```
ray_trainer.fit()
    |
    v
_execute_synchronization()
    |
    v
synchronizer.execute_sync(mapping={1:0, 2:0, 3:0, 4:0, 5:0, 6:0, 7:0})
    |
    +-- _synchronize_envs_parallel(targets=[1,2,3,4,5,6,7], source=0)
            |
            +-- Phase 1: Parallel Reset
            |       |-- reset_async(1)           <- fire future
            |       |-- reset_async(2)           <- fire future
            |       |-- reset_async(3)           <- fire future
            |       |-- ... (all 7 futures)
            |       +-- ray.get([f1,f2,...,f7])  <- WAIT ONCE for all
            |
            +-- Phase 2: Parallel Action Replay (per action step)
            |       |-- For action_0:
            |       |       |-- step_async(1, action_0)
            |       |       |-- step_async(2, action_0)
            |       |       |-- ... (all 7 futures)
            |       |       +-- ray.get([...])   <- WAIT ONCE
            |       |-- For action_1:
            |       |       |-- step_async(1, action_1)
            |       |       |-- ... 
            |       |       +-- ray.get([...])   <- WAIT ONCE
            |       +-- ...
            |
            +-- Phase 3: Copy Memory (in-process, fast)
                    |-- copy_memory(0->1)
                    |-- copy_memory(0->2)
                    |-- ...
```

---

## 6. Verification Checklist

### Code Locations to Verify

| Component | File | Lines | Verified |
|-----------|------|-------|----------|
| `execute_sync` current impl | `synchronizer.py` | 136-178 | [x] |
| `_synchronize_single_env` ALFWorld | `synchronizer.py` | 527-574 | [x] |
| `reset_single_env` blocking | `envs.py` | 424-437 | [x] |
| `step_single_env` blocking | `envs.py` | 439-450 | [x] |
| `step_single_env_with_memory` | `env_manager.py` | 375-405 | [x] |
| `replay_actions_on_env` sequential | `env_manager.py` | 407-418 | [x] |
| Ray worker actors | `envs.py` | 56-280 | [x] |

### Call Chain During Action Replay

```
synchronizer._synchronize_single_env()
    |
    +-- env_manager.replay_actions_on_env(env_id, action_sequence)   # Line 407
            |
            +-- for record in action_sequence:                       # Sequential loop
                    |
                    +-- env_manager.step_single_env_with_memory()    # Line 375
                            |
                            +-- envs.step_single_env(env_id, action) # Line 439
                                    |
                                    +-- ray.get(future)              # BLOCKING
```

### Key Discovery: Parallel Pattern Already Exists

**The batch `step()` and `reset()` methods in `envs.py` ALREADY use the parallel pattern:**

```python
# Batch step (envs.py:326-367) - PARALLEL
futures = []
for i, worker in enumerate(self.workers):
    future = worker.step.remote(actions[i])
    futures.append(future)
results = ray.get(futures)  # Wait for ALL at once - PARALLEL
```

```python
# Batch reset (envs.py:369-401) - PARALLEL
futures = []
for i, worker in enumerate(self.workers):
    future = worker.reset.remote(skip_reset=skip_reset)
    futures.append(future)
results = ray.get(futures)  # Wait for ALL at once - PARALLEL
```

**Only the single-env methods are blocking:**

```python
# Single reset (envs.py:424-437) - BLOCKING
future = self.workers[env_id].load_and_reset.remote(gamefile)
obs, info = ray.get(future)  # Blocks IMMEDIATELY after one call
```

**Implication:** The parallel pattern is proven to work in this codebase. We just need to apply it to the sync scenario.

---

### Questions/Uncertainties

1. **Q: Does `load_and_reset` handle concurrent calls from multiple env_managers?**
   - Current code creates a new TextWorld gym per call
   - Each Ray actor is independent, so concurrent calls to DIFFERENT actors are safe
   - ANSWER: Safe - each target env is a different actor

2. **Q: Are there any shared state issues when multiple targets sync from same source simultaneously?**
   - Memory copy uses `list()` and direct assignment
   - Action sequences use `copy.deepcopy()`
   - Source state is READ-ONLY during sync
   - ANSWER: Safe - source is not modified, targets are independent actors

3. **Q: What happens if one target finishes (done=True) during replay but others continue?**
   - Current sequential approach handles this per-env
   - Parallel approach tracks `active_env_ids` set
   - Each env's done status is independent
   - ANSWER: Need to track per-env done status in parallel loop

4. **Q: Is there any order dependency in the sync_mapping dict iteration?**
   - Current code uses `dict.items()` which is insertion-ordered in Python 3.7+
   - Parallel approach groups by source first
   - ANSWER: No order dependency - targets are independent

5. **Q: Can we use the existing batch `step()` method for action replay?**
   - Existing `step()` takes `actions: List[str]` for ALL envs
   - For sync, we only want to step SPECIFIC envs (the targets), not all
   - ANSWER: Need new method or filter mechanism

---

## 7. Testing Plan

### Unit Tests

1. **Test parallel reset**: Reset 8 envs to same gamefile, verify all have same initial state
2. **Test parallel replay**: Replay 10 actions on 7 envs, verify all have same final state
3. **Test early termination**: If env 3 finishes at action 5, verify it's excluded from actions 6-10
4. **Test memory consistency**: After parallel sync, verify memory identical between source and all targets

### Integration Tests

1. **Timing comparison**: Run sync with N=7, M=10 with both sequential and parallel, measure speedup
2. **State equivalence**: After sync, verify `envs.current_obs[target] == envs.current_obs[source]` for all targets
3. **GRPO training**: Run 10 training steps with parallel sync, verify no regressions

### Performance Benchmarks

| Metric | Sequential | Parallel | Speedup |
|--------|------------|----------|---------|
| Reset 7 envs | ~210ms | ~30ms | 7x |
| Replay 10 actions x 7 envs | ~1400ms | ~200ms | 7x |
| Total sync (10 actions) | ~1.6s | ~0.23s | 7x |

---

## 8. Migration Path

### Phase 1: Add Async Methods (Non-Breaking)
- Add `reset_single_env_async`, `step_single_env_async` to `envs.py`
- Add `collect_reset_results`, `collect_step_results` to `envs.py`
- Existing sync code unchanged

### Phase 2: Add Parallel Sync (Feature Flag)
- Add `_synchronize_envs_parallel` to `synchronizer.py`
- Add config option `env.sync_parallel: true/false`
- Default to `false` (existing behavior)

### Phase 3: Enable by Default
- After testing, set `env.sync_parallel: true` as default
- Deprecate sequential sync path
- Remove feature flag in future release

---

## 9. Configuration

```yaml
env:
  enable_sync: true
  sync_strategy: 'random'  # or 'major'
  sync_frequency: 1
  sync_parallel: true      # NEW: Enable parallel sync
```

---

## 10. Appendix: Current Code References

### A. Sequential execute_sync (synchronizer.py:136-177)

```python
def execute_sync(
    self,
    sync_mapping: Dict[int, int],
    env_manager,
    training_step: int
):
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
```

### B. Blocking reset_single_env (envs.py:424-437)

```python
def reset_single_env(self, env_id: int, gamefile: str = None):
    """Reset a specific worker, optionally loading a specific game file."""
    if gamefile is not None:
        future = self.workers[env_id].load_and_reset.remote(gamefile)
    else:
        future = self.workers[env_id].reset.remote(skip_reset=False)
    
    obs, info = ray.get(future)  # <-- BLOCKING CALL (line 431)
    
    for k in info.keys():
        info[k] = info[k][0]
    self.prev_admissible_commands[env_id] = info['admissible_commands']
    
    return obs[0], info
```

### C. Blocking step_single_env (envs.py:439-450)

```python
def step_single_env(self, env_id: int, action: str):
    """Step a specific worker."""
    future = self.workers[env_id].step.remote(action)
    obs, scores, dones, info = ray.get(future)  # <-- BLOCKING CALL (line 442)
    
    for k in info.keys():
        info[k] = info[k][0]
    self.prev_admissible_commands[env_id] = info['admissible_commands']
    
    reward = compute_reward(info, self.multi_modal)
    
    return obs[0], reward, dones[0], info
```

### D. step_single_env_with_memory (env_manager.py:375-405)

```python
def step_single_env_with_memory(self, env_id: int, action: str, record_to_synchronizer: bool = True):
    """Execute action on single env and record to memory."""
    obs, reward, done, info = self.envs.step_single_env(env_id, action)  # <-- Calls blocking envs.py method
    
    self.memory.store_single(env_id, {
        'text_obs': self.pre_text_obs[env_id],
        'action': action
    })
    
    self.pre_text_obs[env_id] = obs
    self.current_obs[env_id] = obs
    self.current_action_histories[env_id].append(action)
    
    # ... synchronizer recording and done handling ...
    
    return obs, reward, done, info
```

---

## 11. Summary

| Aspect | Current | Proposed |
|--------|---------|----------|
| Reset pattern | Sequential blocking | Parallel fire + batch wait |
| Step pattern | Sequential blocking | Parallel fire + batch wait |
| Estimated speedup | 1x | ~7x for 7 targets |
| Breaking changes | N/A | None (additive) |
| Risk | N/A | Low (feature flagged) |

---

## 12. Implementation Verification (2024-12-26)

### Files Modified

1. `envs.py`: Added `reset_envs_batch()`, `step_envs_batch()`
2. `env_manager.py`: Added `reset_envs_parallel()`, `replay_actions_parallel()`
3. `synchronizer.py`: Added `_synchronize_envs_parallel()`, overrode `execute_sync()` with feature flag

### Line-by-Line State Comparison

| State Variable | Sequential Final | Parallel Final | Match |
|----------------|------------------|----------------|-------|
| `envs.workers[target].completed` | False (reset) | False (reset) | YES |
| `env_manager.current_obs[target]` | Source obs | Source obs | YES |
| `env_manager.current_action_histories[target]` | Source history | Source history | YES |
| `env_manager.completed_flags[target]` | Source flag | Source flag | YES |
| `env_manager.tasks[target]` | From reset obs | From reset obs | YES |
| `env_manager.pre_text_obs[target]` | Source obs | Source obs | YES |
| `env_manager.gamefile[target]` | Source gamefile | Source gamefile | YES |
| `env_manager.memory[target]` | Source memory | Source memory | YES |
| `synchronizer._current_observations[target]` | Source obs | Source obs | YES |
| `synchronizer._completed_flags[target]` | False | False | YES |
| `synchronizer._action_sequences[target]` | Source sequence | Source sequence | YES |

### Known Issue (Pre-existing, affects both paths)

If a target unexpectedly finishes during replay (done=True when source did not finish), the Ray worker's internal `completed` flag is set to True but not reset in Phase 3. This could cause the worker to return cached state in subsequent training steps.

**Mitigation**: TextWorld is deterministic. Same gamefile + same actions = same result. If source did not finish, target should not finish.

### Feature Flag

```yaml
env:
  sync_parallel: true  # Enable parallel sync
```

