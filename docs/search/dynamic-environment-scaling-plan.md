# Dynamic Environment Scaling Implementation Plan

## Overview

This document describes a detailed implementation plan for supporting dynamic environment count per training step in verl-agent. The design leverages the existing `EnvironmentSynchronizer` mechanism to synchronize newly added environments to existing high-performing environments.

## Table of Contents

1. [Ray Worker Strategy Analysis](#ray-worker-strategy-analysis)
2. [Inactive Worker Analysis](#inactive-worker-analysis-pre-allocation-concerns)
3. [Current Architecture Analysis](#current-architecture-analysis)
4. [Design Goals](#design-goals)
5. [Component Modifications](#component-modifications)
6. [Implementation Plan](#implementation-plan)
7. [API Design](#api-design)
8. [Open Questions](#open-questions)
9. [Risk Analysis](#risk-analysis)
10. [Implementation TODO Checklist](#implementation-todo-checklist)

---

## Ray Worker Strategy Analysis

Based on Ray documentation, there are two fundamental approaches for managing dynamic worker counts. This section analyzes both and provides a recommendation for verl-agent.

### Strategy 1: Pre-allocation (Pool-Based)

Pre-allocate all Ray workers up to `max_envs` at initialization, then activate/deactivate them as needed.

```python
# Pre-allocate workers at initialization
class ARCMultiProcessEnv:
    def __init__(self, ..., max_envs=128, initial_envs=4):
        # Create ALL workers upfront
        for i in range(max_envs):
            worker = ARCWorker.remote(self.mode, env_kwargs)
            self.workers.append(worker)
        
        self.active_env_count = initial_envs  # Only use first 4
    
    def add_environments(self, count):
        # Just increment counter - workers already exist
        self.active_env_count += count
```

**Ray Documentation Evidence:**
- Ray's `ActorPool` utility uses a fixed pool: *"The ActorPool is fixed in size, unlike task-based approach where the number of parallel tasks can be dynamic"* (Ray Docs: batch_prediction.ipynb)
- Actors run in dedicated processes that persist until explicitly terminated
- Actor creation involves process spawning, which has overhead

**Pros:**
| Advantage | Description |
|-----------|-------------|
| Instant scaling | Workers already running, no initialization delay |
| Predictable resources | All resources reserved at start |
| No allocation failures | Can't fail to get resources mid-training |
| Simpler error handling | Workers verified working at init time |
| API connections ready | ARC-AGI API sessions already established |

**Cons:**
| Disadvantage | Description |
|--------------|-------------|
| Higher initial memory | 128 workers use ~6-25 GB even when idle |
| Resource waste | Reserved resources can't be used by others |
| Max capacity fixed | Must know max_envs in advance |

### Strategy 2: Dynamic Creation/Deletion

Create Ray workers on-demand using `Actor.remote()` and destroy with `ray.kill()`.

```python
# Create workers dynamically
class ARCMultiProcessEnv:
    def __init__(self, ..., initial_envs=4):
        # Only create initial workers
        for i in range(initial_envs):
            worker = ARCWorker.remote(self.mode, env_kwargs)
            self.workers.append(worker)
    
    def add_environments(self, count):
        # Create NEW workers on demand
        for i in range(count):
            worker = ARCWorker.remote(self.mode, env_kwargs)
            self.workers.append(worker)
    
    def remove_environments(self, count):
        # Kill workers to free resources
        for i in range(count):
            worker = self.workers.pop()
            ray.kill(worker)  # Force terminate
```

**Ray Documentation Evidence:**
- *"Unlike tasks, Ray doesn't reuse the Python processes that run Ray Actors. Ray terminates them when you delete the Actor."* (Ray Docs: actors.rst)
- `ray.kill(actor_handle)` immediately terminates the actor process
- Actors can be created dynamically by supervisors (tree-of-actors pattern)
- `__ray_shutdown__()` method allows graceful cleanup before termination

**Pros:**
| Advantage | Description |
|-----------|-------------|
| Lower initial memory | Only active workers consume resources |
| True elastic scaling | No predetermined max_envs limit |
| Better resource sharing | Resources returned when not needed |
| Cloud cost efficiency | Pay only for what you use |

**Cons:**
| Disadvantage | Description |
|--------------|-------------|
| Scaling latency | Worker creation takes 1-5 seconds each |
| Initialization overhead | Each new worker must: spawn process, load code, connect to ARC-AGI API |
| Resource availability risk | Cluster may not have resources when scaling up |
| Complex error handling | Must handle creation failures gracefully |
| API rate limits | New ARC-AGI connections may hit rate limits |

### Strategy 3: Hybrid Approach (RECOMMENDED)

Combine both strategies: pre-allocate a "warm pool" of workers, but allow dynamic expansion beyond.

```python
class ARCMultiProcessEnv:
    def __init__(self, ..., initial_envs=4, warm_pool_size=32, max_envs=128):
        self.warm_pool_size = warm_pool_size
        self.max_envs = max_envs
        
        # Pre-allocate warm pool
        for i in range(warm_pool_size):
            worker = ARCWorker.remote(self.mode, env_kwargs)
            self.workers.append(worker)
        
        self.active_env_count = initial_envs
    
    def add_environments(self, count):
        new_active = self.active_env_count + count
        
        if new_active <= len(self.workers):
            # Use pre-allocated workers (fast path)
            self.active_env_count = new_active
        else:
            # Create additional workers (slow path)
            needed = new_active - len(self.workers)
            for i in range(needed):
                worker = ARCWorker.remote(self.mode, env_kwargs)
                self.workers.append(worker)
            self.active_env_count = new_active
```

**Pros:**
- Fast scaling within warm pool (instant)
- Can still grow beyond warm pool if needed
- Balanced memory vs. flexibility tradeoff
- Graceful degradation if cluster resources unavailable

### Recommendation for verl-agent

**Use Strategy 1 (Pre-allocation) for Phase 1** with the following rationale:

1. **ARC-AGI API Connections**: Each worker maintains an HTTP session to the ARC-AGI API. Pre-allocated workers have established connections ready for immediate use. Dynamic creation requires new API handshakes.

2. **Training Stability**: RL training is sensitive to timing variations. Pre-allocation provides deterministic, predictable scaling without initialization jitter.

3. **Synchronization Reliability**: The existing `EnvironmentSynchronizer` replays action sequences. Pre-allocated workers have already been reset once and are in a known state.

4. **Simpler Implementation**: Pre-allocation requires fewer code changes and has fewer failure modes.

5. **Memory Overhead is Manageable**: With `num_cpus=0.1` per worker, 128 idle workers use ~12.8 logical CPUs. The actual memory per worker (Python process with ARC client) is ~50-200MB, totaling 6-25 GB for max capacity.

**Future Enhancement**: Consider migrating to Strategy 3 (Hybrid) if:
- Memory becomes a constraint
- Dynamic max_envs is required
- Cloud cost optimization becomes important

### Ray API Reference for Implementation

```python
# Creating actors (both strategies)
worker = ARCWorker.remote(mode, env_kwargs)  # Returns actor handle immediately

# Terminating actors (Strategy 2 only)
ray.kill(worker)  # Force kill, immediate
# OR
worker.__ray_terminate__.remote()  # Graceful termination

# Graceful cleanup hook (optional but recommended)
@ray.remote
class ARCWorker:
    def __ray_shutdown__(self):
        # Called on graceful termination
        self.session.close()  # Close ARC-AGI API connection
```

---

## Inactive Worker Analysis (Pre-allocation Concerns)

When using the pre-allocation strategy, workers that are not currently active still exist as running Ray actor processes. This section analyzes the potential problems and required handling.

### Problem 1: ARC-AGI API Session State

**NOTE (Updated 2025-12-20):** Based on user clarification, session timeout and token expiry are **not concerns** for this implementation. Sessions remain valid. The analysis below focuses on correct session/scorecard handling during sync operations.

**Issue:** Each `ARCWorker` creates an `ARCEnv` instance, which initializes an HTTP session (`requests.Session`) to the ARC-AGI API during `__init__`:

```python
# envs.py:137-150 - Called in ARCEnv.__init__()
self._initialize_session()  # Creates self.session = requests.Session()
self._check_server_connection()  # Makes API call to verify
self._fetch_available_games()  # Makes another API call
```

**Session Handling is CORRECT:** The current implementation already handles sessions correctly:
- Sessions are created at `ARCEnv.__init__` (once per worker)
- Sessions are recreated in `_open_scorecard()` intentionally to avoid cookie/state leakage between scorecards
- No additional session validation is needed since timeouts/expiry are not concerns

### Problem 2: Scorecard State

**Issue:** `ARCEnv.reset()` opens a new scorecard via `_open_scorecard()`, which creates server-side game state:

```python
# envs.py:381-401
def _open_scorecard(self):
    self._initialize_session()
    self.session.cookies.clear()
    r = self.session.post(f"{self.root_url}/api/scorecard/open", ...)
    return response_data["card_id"]
```

**Concerns:**
- Inactive pre-allocated workers may be in one of these states:
  1. **Never reset**: No scorecard opened, no game state
  2. **Previously reset but stale**: Old scorecard that may have expired
  3. **Mid-game**: Has active scorecard with partial game progress

**Required Handling:**

When activating an inactive worker, MUST call `reset()` to ensure clean state:

```python
class ARCMultiProcessEnv:
    def activate_worker(self, worker_id: int):
        """Activate a pre-allocated but inactive worker."""
        worker = self.workers[worker_id]
        
        # Step 1: Ensure session is valid
        ray.get(worker.ensure_session_valid.remote())
        
        # Step 2: Reset to get fresh scorecard and clean state
        obs, info = ray.get(worker.reset.remote(seed=0, skip_reset=False))
        
        return obs, info
```

### Problem 3: Resource Consumption by Idle Workers

**Issue:** Each Ray actor is a separate Python process with its own memory space.

**Resource Analysis:**

| Resource | Per Worker (Idle) | 128 Pre-allocated Workers |
|----------|-------------------|---------------------------|
| CPU reservation | 0.1 CPU | 12.8 CPUs reserved |
| Memory (Python + libs) | ~100-150 MB | ~12-20 GB |
| HTTP session | 1 connection | 128 connections |
| File descriptors | ~10-20 per process | ~1,280-2,560 total |

**Concerns:**
- **Memory pressure**: 128 idle workers consume significant RAM
- **CPU reservation**: Ray's scheduler considers reserved CPUs as "used"
- **File descriptor limits**: May hit OS limits (`ulimit -n`)

**Required Handling:**

```python
# Option 1: Lazy initialization (defer ARCEnv creation until first use)
class ARCWorker:
    def __init__(self, mode, env_kwargs):
        self.mode = mode
        self.env_kwargs = env_kwargs
        self.env = None  # Defer creation
        self.initialized = False
    
    def _ensure_initialized(self):
        if not self.initialized:
            self.env = ARCEnv(self.mode, **self.env_kwargs)
            self.initialized = True
    
    def reset(self, seed, skip_reset=False):
        self._ensure_initialized()
        return self.env.reset(seed=seed, skip_reset=skip_reset)

# Option 2: Configure resource limits
# Set lower num_cpus for idle workers, update when activated
env_worker = ray.remote(num_cpus=0.05)(ARCWorker)  # Lower CPU for idle state
```

### Problem 4: Synchronization State Initialization

**Issue:** When activating an inactive worker, the `EnvironmentSynchronizer` must properly initialize tracking structures.

**Current behavior:**
```python
# synchronizer.py:76-80
self._action_sequences = {i: [] for i in range(num_envs)}  # Empty for all
self._current_scores = {i: 0 for i in range(num_envs)}
self._current_states = {i: "NOT_PLAYED" for i in range(num_envs)}
```

**Concerns:**
- Inactive workers have empty action sequences
- When activated and synced, must copy action history from source
- Score/state tracking must be updated atomically

**Required Handling:**

The existing `_synchronize_single_env` handles this correctly:
1. Resets target environment
2. Replays source's action sequence
3. Copies memory
4. Updates tracking structures

Key invariant: **Always sync after activation, never use inactive worker directly.**

### Problem 5: Index Consistency Across Components

**Issue:** Multiple components maintain per-environment data structures indexed by `env_id`:

| Component | Data Structure | Size Assumption |
|-----------|----------------|-----------------|
| `ARCMultiProcessEnv` | `self.workers` list | `len == num_processes` |
| `SimpleMemory` | `self._data` list | `len == batch_size` |
| `EnvironmentSynchronizer` | `_action_sequences` dict | Keys 0..num_envs-1 |
| `ARCEnvironmentManager` | `current_obs`, `current_states`, etc. | Lists of length N |

**Concerns:**
- When `active_env_count < max_envs`, indices may be inconsistent
- `step()` and `reset()` currently assert `len(actions) == num_processes`
- Memory batch size must match environment count

**Required Handling:**

```python
class ARCMultiProcessEnv:
    def step(self, actions, action_data_list):
        # CRITICAL: Only step active environments
        assert len(actions) == self.active_env_count  # Not num_processes!
        
        futures = []
        for i in range(self.active_env_count):
            worker = self.workers[i]
            future = worker.step.remote(actions[i], action_data_list[i])
            futures.append(future)
        
        results = ray.get(futures)
        # ... process results

class SimpleMemory:
    def __init__(self, batch_size, max_batch_size=None):
        self.batch_size = batch_size
        self.max_batch_size = max_batch_size or batch_size
        # Pre-allocate to max, but only use batch_size
        self._data = [[] for _ in range(self.max_batch_size)]
```

### Problem 6: Worker Initialization Order

**Issue:** Pre-allocated workers are created in parallel but may initialize at different times.

```python
# envs.py:734-739
for i in range(self.num_processes):
    worker = env_worker.remote(self.mode, env_kwargs)  # Async creation
    self.workers.append(worker)
# Worker initialization happens in parallel on Ray
```

**Concerns:**
- Some workers may fail initialization (API connection errors)
- All workers should be verified before training starts
- Failed workers should be recreated or excluded

**Required Handling:**

```python
class ARCMultiProcessEnv:
    def __init__(self, ..., max_envs=128, initial_envs=4):
        # Create workers
        for i in range(max_envs):
            worker = env_worker.remote(self.mode, env_kwargs)
            self.workers.append(worker)
        
        # CRITICAL: Verify all workers are initialized
        # This blocks until all workers complete __init__
        init_futures = [w.is_ready.remote() for w in self.workers]
        results = ray.get(init_futures)
        
        failed_workers = [i for i, r in enumerate(results) if not r]
        if failed_workers:
            logger.warning(f"Workers {failed_workers} failed to initialize")
            # Handle failed workers: recreate or reduce max_envs

class ARCWorker:
    def is_ready(self):
        """Check if worker is properly initialized."""
        return self.env is not None and self.env.session is not None
```

### Sync Flow Analysis: HTTP Sessions and Scorecards

This section traces through the exact HTTP session and scorecard operations during the synchronization process to verify no operations are duplicated or missing.

#### Scenario: Scale from 4 to 8 environments, sync new 4 with existing 4

**Initial State:**
- 128 `ARCEnv` instances created at initialization
- Environments 0-3: Active, have scorecards, have played actions
- Environments 4-127: Inactive, have sessions (from `__init__`), NO scorecards

**Sync Operation:** Call `_synchronize_single_env(target_env_id=4, source_env_id=0, ...)`

#### Step-by-Step HTTP/Scorecard Operations

```
STEP 1: reset_single_env(env_id=4)
  |
  +-- ARCMultiProcessEnv.reset_single_env(env_id=4)
  |     |
  |     +-- worker.reset.remote(seed=0, skip_reset=False)
  |           |
  |           +-- ARCEnv.reset(skip_reset=False)
  |                 |
  |                 +-- _open_scorecard()
  |                       |
  |                       +-- _initialize_session()  [SESSION RECREATED - intentional]
  |                       |     - Closes old session (if exists)
  |                       |     - Creates new requests.Session()
  |                       |     - Sets headers (X-API-Key, etc.)
  |                       |
  |                       +-- session.cookies.clear()  [CLEARS COOKIES]
  |                       |
  |                       +-- POST /api/scorecard/open  [SCORECARD OPENED]
  |                             - Returns new card_id
  |
  +-- Returns (obs, info) with state="NOT_PLAYED", score=0

STEP 2: replay_actions_on_env(env_id=4, source_sequence)
  |
  +-- For each action in source_sequence:
        |
        +-- step_single_env_with_memory(env_id=4, ...)
              |
              +-- ARCMultiProcessEnv.step_single_env(env_id=4, action, action_data)
                    |
                    +-- worker.step.remote(action, action_data)
                          |
                          +-- ARCEnv.step(action, action_data)
                                |
                                +-- POST /api/cmd/{ACTION}  [ACTION EXECUTED]
                                      - Uses existing session
                                      - Uses card_id from Step 1

STEP 3: copy_env_state(source_env_id=0, target_env_id=4)
  |
  +-- memory.copy_memory(0, 4)  [NO HTTP OPERATIONS]
```

#### Verification: No Duplicate Operations

| Operation | Count | Correctness |
|-----------|-------|-------------|
| Session creation (per sync) | 1 | CORRECT - Recreated in `_open_scorecard()` to avoid state leakage |
| Scorecard open | 1 | CORRECT - New scorecard for target environment |
| Scorecard close (old) | 0 | **MINOR ISSUE** - Old scorecard not closed (see below) |
| Action API calls | N | CORRECT - Exactly matches source action count |
| Cookie clear | 1 | CORRECT - Prevents cross-scorecard contamination |

#### Verification: No Missing Operations

| Required Operation | Status | Notes |
|-------------------|--------|-------|
| Session for target env | EXISTS | Created at `ARCEnv.__init__`, recreated in sync |
| Scorecard for target env | OPENED | Via `_open_scorecard()` in `reset()` |
| All source actions replayed | REPLAYED | Via `replay_actions_on_env()` |
| Memory copied | COPIED | Via `copy_env_state()` |
| State verified | VERIFIED | Assertions in `_synchronize_single_env()` |

#### Issue: Orphaned Scorecards

**Scenario 1: Active environment being synced**

When syncing environment 0 (already active) to environment 2:
- Environment 0 has an existing `card_id` from previous training
- `reset_single_env(0)` opens a NEW scorecard
- The OLD scorecard is never closed via `POST /api/scorecard/close`

**Scenario 2: Scale down (deactivation)**

When deactivating environments 4-7:
- They have open scorecards from when they were active
- Scorecards are never closed

**REQUIRED FIX: Close Scorecards on Scale Down**

When scaling down environments, scorecards MUST be closed to:
1. Prevent orphaned scorecards on the ARC-AGI API server
2. Allow proper tracking of agent performance
3. Free server-side resources

**Implementation:**

```python
class ARCEnv:
    def close_scorecard(self):
        """Close the current scorecard via API call."""
        if self.card_id is not None:
            self.session.post(
                f"{self.root_url}/api/scorecard/close",
                json={"card_id": self.card_id},
                timeout=10
            )
            logger.info(f"Closed scorecard {self.card_id}")
            self.card_id = None
    
    def _open_scorecard(self):
        """Open a new scorecard session."""
        # Close existing scorecard first (if any)
        self.close_scorecard()
        
        self._initialize_session()
        self.session.cookies.clear()
        # ... rest unchanged


class ARCWorker:
    def close_scorecard(self):
        """Close the current scorecard (called during scale down)."""
        self.env.close_scorecard()


class ARCMultiProcessEnv:
    def remove_environments(self, count: int) -> List[int]:
        """
        Deactivate environments with proper scorecard cleanup.
        """
        removed_ids = []
        for i in range(count):
            removed_id = self.active_env_count - 1 - i
            if removed_id < 0:
                raise ValueError("Cannot remove: no active environments")
            
            # CRITICAL: Close scorecard before deactivating
            ray.get(self.workers[removed_id].close_scorecard.remote())
            
            removed_ids.append(removed_id)
        
        self.active_env_count -= count
        return removed_ids
```

**Impact Assessment:**

Based on ARC-AGI API documentation (`docs/arcagi.md`):
- Scorecards track agent performance per session
- `POST /api/scorecard/close` properly terminates the scorecard
- Closing scorecards is now **REQUIRED** during scale down operations

### Summary: Pre-allocation Checklist

Before implementing pre-allocation, ensure the following are addressed:

| Requirement | Status | Notes |
|-------------|--------|-------|
| Session validity check before activation | NOT NEEDED | Sessions don't timeout/expire per user clarification |
| Clean reset on activation | NEEDED | Always reset before first use (opens scorecard) |
| Lazy ARCEnv initialization (optional) | OPTIONAL | Reduces memory for idle workers |
| Index consistency in step/reset | NEEDED | Use `active_env_count` not `num_processes` |
| Worker initialization verification | NEEDED | Block until all workers ready |
| Memory pre-allocation with max size | NEEDED | Pre-allocate to max_batch_size |
| Synchronizer support for max_envs | NEEDED | Pre-allocate tracking dicts |
| Graceful handling of worker failures | RECOMMENDED | Retry or exclude failed workers |
| Close orphaned scorecards | OPTIONAL | Add `close_scorecard()` before opening new one |

### Sync Flow: Session/Scorecard Correctness Summary

| Operation | Duplicated? | Missing? | Notes |
|-----------|-------------|----------|-------|
| HTTP Session creation | NO | NO | Recreated intentionally in `_open_scorecard()` |
| Scorecard open | NO | NO | Opened once per sync via `reset()` |
| Scorecard close (old) | N/A | YES (minor) | Orphaned scorecards not closed |
| Action replay | NO | NO | All source actions replayed exactly once |
| Cookie clear | NO | NO | Cleared once per sync |
| Memory copy | NO | NO | Copied once via `copy_env_state()` |

---

## Current Architecture Analysis

### Environment Lifecycle (Current)

```
Initialization (once):
  main_ppo.py -> make_envs(config)
       |
       v
  ARCMultiProcessEnv.__init__()
       |
       +-- Creates N Ray workers (fixed at init)
       +-- N = env_num * group_n = train_batch_size * rollout.n
       |
       v
  ARCEnvironmentManager wraps multi-process env
       |
       +-- Initializes SimpleMemory(batch_size=N)
       +-- Initializes EnvironmentSynchronizer(num_envs=N)

Training Loop (repeated):
  for each training step:
       |
       v
  TrajectoryCollector.multi_turn_loop()
       |
       +-- Processes batch of size N
       +-- Calls envs.step(actions) for all N envs
       |
       v
  (Optional) EnvironmentSynchronizer.execute_sync()
       |
       +-- Syncs underperforming envs to high performers
       +-- Uses replay_actions_on_env() mechanism
```

### Key Components and Their Fixed-Size Dependencies

| Component | File | Fixed-Size Element | Current Behavior |
|-----------|------|-------------------|------------------|
| `ARCMultiProcessEnv` | `envs.py:697` | `self.workers` list | Created at `__init__`, length = `num_processes` |
| `SimpleMemory` | `memory.py:19` | `self._data` list | Reset to `batch_size` slots at `reset()` |
| `EnvironmentSynchronizer` | `synchronizer.py:56` | `_action_sequences` dict | Keys 0..N-1 created at `__init__` |
| `ARCEnvironmentManager` | `arc_env_manager.py:27` | `pre_obs`, `current_obs`, `current_states` | Lists of length N |
| DataLoader | `ray_trainer.py:600` | `batch_size` | Fixed `train_batch_size` |

### Existing Synchronization Mechanism

The `EnvironmentSynchronizer` already provides critical functionality for state copying:

```python
# synchronizer.py:283-445
def _synchronize_single_env(self, target_env_id, source_env_id, env_manager, training_step):
    """
    Process:
    1. Reset target environment API to initial state
    2. Replay source's actions to sync API state
    3. Clear memory built during replay
    4. Copy memory directly from source
    5. Verify state matches
    """
    # Deep copy source sequence
    source_sequence = copy.deepcopy(self._action_sequences[source_env_id])
    
    # Reset and replay
    env_manager.reset_single_env(target_env_id)
    env_manager.memory.clear_single_env(target_env_id)
    final_score, final_state = env_manager.replay_actions_on_env(target_env_id, source_sequence)
    
    # Copy memory from source
    env_manager.copy_env_state(source_env_id, target_env_id)
```

**Key Reusable Methods:**

1. `env_manager.reset_single_env(env_id)` - Reset individual environment
2. `env_manager.replay_actions_on_env(env_id, action_sequence)` - Replay actions deterministically
3. `env_manager.memory.copy_memory(source_id, target_id)` - Copy memory state
4. `env_manager.memory.clear_single_env(env_id)` - Clear memory for one env

---

## Design Goals

### Primary Goals

1. **Scale Up**: Add new environments dynamically and sync them to existing high-performers
2. **Scale Down**: Gracefully remove environments (stop using workers, keep them idle)
3. **State Consistency**: New environments must have identical state to their sync source
4. **Training Continuity**: Training should continue seamlessly after scaling

### Design Decision: Pre-allocation Strategy

Based on the [Ray Worker Strategy Analysis](#ray-worker-strategy-analysis), we adopt **Strategy 1 (Pre-allocation)** for Phase 1:

- All workers (up to `max_envs`) are created at initialization
- Scaling activates/deactivates workers without creating/destroying processes
- This provides instant scaling with no initialization latency
- Worker resources remain allocated even when inactive

### Non-Goals (Phase 1)

1. Dynamic DataLoader batch size changes (handle via padding/masking)
2. Worker resource reclamation (idle workers remain allocated - by design)
3. Automatic scaling triggers (left as hooks for future implementation)
4. Dynamic worker creation beyond pre-allocated pool (deferred to Phase 2)

---

## Component Modifications

### 1. ARCMultiProcessEnv Modifications

**File:** `agent_system/environments/env_package/arcagi/envs.py`

**Changes Required:**

```python
class ARCMultiProcessEnv(gym.Env):
    def __init__(self, ..., max_envs=None, initial_envs=None):
        """
        New parameters:
            max_envs: Maximum number of environments to pre-allocate.
                      If None, defaults to env_num * group_n (current behavior).
            initial_envs: Number of environments to start with.
                          If None, defaults to env_num * group_n.
        """
        self.num_processes = env_num * group_n
        self.max_envs = max_envs or self.num_processes
        self.active_env_count = initial_envs or self.num_processes
        
        # Pre-allocate workers up to max_envs
        for i in range(self.max_envs):
            worker = env_worker.remote(self.mode, env_kwargs)
            self.workers.append(worker)
        
        # CRITICAL: Verify all workers are properly initialized
        self._verify_workers_initialized()
    
    def _verify_workers_initialized(self):
        """Block until all pre-allocated workers are confirmed ready."""
        init_futures = [w.is_ready.remote() for w in self.workers]
        results = ray.get(init_futures)
        
        failed = [i for i, r in enumerate(results) if not r]
        if failed:
            logger.error(f"Workers {failed} failed to initialize")
            raise RuntimeError(f"Failed to initialize {len(failed)} workers")
    
    def activate_worker(self, worker_id: int) -> Tuple[Any, Dict]:
        """
        Safely activate a pre-allocated but inactive worker.
        
        CRITICAL: Inactive workers may have stale sessions or no scorecard.
        This method ensures the worker is in a valid state before use.
        
        Args:
            worker_id: Index of the worker to activate
            
        Returns:
            (obs, info) from the worker reset
        """
        worker = self.workers[worker_id]
        
        # Step 1: Ensure HTTP session is valid (may have timed out)
        ray.get(worker.ensure_session_valid.remote())
        
        # Step 2: Reset to get fresh scorecard and clean game state
        # NEVER skip_reset for inactive workers - they need full initialization
        obs, info = ray.get(worker.reset.remote(seed=0, skip_reset=False))
        
        return obs, info
    
    def add_environments(self, count: int) -> List[int]:
        """
        Activate additional environments from the pre-allocated pool.
        
        IMPORTANT: Each newly activated worker is properly initialized
        via activate_worker() before being marked as active.
        
        Args:
            count: Number of environments to add
            
        Returns:
            List of newly activated environment IDs
        """
        new_env_ids = []
        for i in range(count):
            new_id = self.active_env_count + i
            if new_id >= self.max_envs:
                raise ValueError(f"Cannot add env {new_id}: max_envs={self.max_envs}")
            
            # CRITICAL: Initialize inactive worker before activation
            self.activate_worker(new_id)
            new_env_ids.append(new_id)
        
        self.active_env_count += count
        return new_env_ids
    
    def remove_environments(self, count: int) -> List[int]:
        """
        Deactivate environments (workers remain allocated but unused).
        
        NOTE: Workers are NOT killed. They remain idle and can be
        reactivated later. Their sessions may become stale.
        
        Args:
            count: Number of environments to remove from active set
            
        Returns:
            List of deactivated environment IDs
        """
        removed_ids = []
        for i in range(count):
            removed_id = self.active_env_count - 1 - i
            if removed_id < 0:
                raise ValueError("Cannot remove: no active environments")
            removed_ids.append(removed_id)
        
        self.active_env_count -= count
        return removed_ids
    
    def step(self, actions, action_data_list):
        """Modified to only step active environments."""
        # CRITICAL: Changed from num_processes to active_env_count
        assert len(actions) == self.active_env_count, \
            f"Actions count {len(actions)} != active_env_count {self.active_env_count}"
        
        futures = []
        for i in range(self.active_env_count):
            worker = self.workers[i]
            future = worker.step.remote(actions[i], action_data_list[i])
            futures.append(future)
        
        results = ray.get(futures)
        # ... process results for active environments only
    
    def reset(self, skip_reset=False):
        """Modified to only reset active environments."""
        # CRITICAL: Only process workers[:active_env_count]
        futures = []
        for i in range(self.active_env_count):
            worker = self.workers[i]
            future = worker.reset.remote(seeds[i], skip_reset=skip_reset)
            futures.append(future)
        
        results = ray.get(futures)
        # ... process results


class ARCWorker:
    """Extended with inactive worker handling methods."""
    
    def __init__(self, mode, env_kwargs):
        self.mode = mode
        self.env_kwargs = env_kwargs
        self.env = ARCEnv(mode, **env_kwargs)
        self.initial_reset_done = False
    
    def is_ready(self) -> bool:
        """Check if worker is properly initialized."""
        return (
            self.env is not None and 
            hasattr(self.env, 'session') and 
            self.env.session is not None
        )
    
    def ensure_session_valid(self) -> bool:
        """
        Validate and refresh HTTP session if needed.
        
        Inactive workers may have stale sessions that timed out.
        This method ensures the session is ready for use.
        
        Returns:
            True if session is valid (possibly after refresh)
        """
        # Quick health check
        is_valid = self._test_session_health()
        
        if not is_valid:
            # Reinitialize session
            logger.warning(f"Refreshing stale session for worker")
            self.env._initialize_session()
        
        return True
    
    def _test_session_health(self) -> bool:
        """Quick health check for HTTP session validity."""
        response = self.env.session.get(
            f"{self.env.root_url}/api/games",
            timeout=5
        )
        return response.status_code == 200
```

### 2. SimpleMemory Modifications

**File:** `agent_system/memory/memory.py`

**Changes Required:**

```python
class SimpleMemory(BaseMemory):
    def expand(self, additional_count: int):
        """
        Expand memory capacity to accommodate new environments.
        
        Args:
            additional_count: Number of new environment slots to add
        """
        for _ in range(additional_count):
            self._data.append([])
        self.batch_size += additional_count
    
    def shrink(self, count: int):
        """
        Shrink memory capacity (removes from the end).
        
        Args:
            count: Number of environment slots to remove
        """
        for _ in range(count):
            if len(self._data) > 0:
                self._data.pop()
        self.batch_size = len(self._data)
    
    def get_active_count(self) -> int:
        """Return current number of environment slots."""
        return self.batch_size
```

### 3. EnvironmentSynchronizer Modifications

**File:** `agent_system/environments/synchronizer.py`

**Changes Required:**

```python
class EnvironmentSynchronizer:
    def __init__(self, num_envs: int, config, max_envs: int = None):
        """
        New parameter:
            max_envs: Maximum environments to support for dynamic scaling
        """
        self.num_envs = num_envs  # Currently active
        self.max_envs = max_envs or num_envs
        self.config = config
        
        # Pre-allocate tracking structures for max capacity
        self._action_sequences = {i: [] for i in range(self.max_envs)}
        self._current_scores = {i: 0 for i in range(self.max_envs)}
        self._current_states = {i: "NOT_PLAYED" for i in range(self.max_envs)}
    
    def add_environments(self, new_env_ids: List[int], source_env_ids: List[int], env_manager, training_step: int):
        """
        Add new environments and synchronize them to source environments.
        
        This method leverages the existing _synchronize_single_env mechanism.
        
        Args:
            new_env_ids: List of new environment IDs to activate
            source_env_ids: List of source environment IDs to sync from
                           (must be same length as new_env_ids, or single ID for broadcast)
            env_manager: ARCEnvironmentManager instance
            training_step: Current training step
        """
        import time
        start_time = time.time()
        
        # Validate
        if len(source_env_ids) == 1:
            source_env_ids = source_env_ids * len(new_env_ids)
        assert len(new_env_ids) == len(source_env_ids)
        
        logger.warning(
            f"[DYNAMIC_SCALE_UP] Adding {len(new_env_ids)} environments at step {training_step}. "
            f"New IDs: {new_env_ids}, Sources: {source_env_ids}"
        )
        
        # Update active count
        self.num_envs = max(self.num_envs, max(new_env_ids) + 1)
        
        for new_id, source_id in zip(new_env_ids, source_env_ids):
            # Validate source exists and has actions
            if source_id >= self.num_envs or len(self._action_sequences[source_id]) == 0:
                raise ValueError(
                    f"Invalid source env {source_id} for new env {new_id}. "
                    f"Source must be active with recorded actions."
                )
            
            # Reset new environment first (it may be in undefined state)
            env_manager.reset_single_env(new_id)
            env_manager.memory.clear_single_env(new_id)
            
            # Use existing sync mechanism
            self._synchronize_single_env(
                target_env_id=new_id,
                source_env_id=source_id,
                env_manager=env_manager,
                training_step=training_step
            )
        
        elapsed = time.time() - start_time
        logger.warning(
            f"[DYNAMIC_SCALE_UP] Completed adding {len(new_env_ids)} environments in {elapsed:.2f}s"
        )
    
    def remove_environments(self, env_ids: List[int]):
        """
        Mark environments as inactive (data preserved for potential reactivation).
        
        Args:
            env_ids: List of environment IDs to deactivate
        """
        logger.warning(f"[DYNAMIC_SCALE_DOWN] Deactivating environments: {env_ids}")
        
        # Update active count to exclude removed envs
        remaining_ids = set(range(self.num_envs)) - set(env_ids)
        if remaining_ids:
            self.num_envs = max(remaining_ids) + 1
        else:
            self.num_envs = 0
    
    def evaluate_sync_policy(self, sync_score_gap: int, sync_strategy: str = 'random') -> Dict[int, int]:
        """Modified to only consider active environments."""
        scores = {env_id: self._current_scores[env_id] for env_id in range(self.num_envs)}
        # ... rest unchanged
```

### 4. ARCEnvironmentManager Modifications

**File:** `agent_system/environments/arc_env_manager.py`

**Changes Required:**

```python
class ARCEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config, max_envs=None):
        """
        New parameter:
            max_envs: Maximum environments for dynamic scaling
        """
        super().__init__(envs, projection_f, config)
        self.max_envs = max_envs or self.envs.num_processes
        
        # Pre-allocate state tracking lists to max capacity
        self.current_obs = [None] * self.max_envs
        self.current_states = ["NOT_PLAYED"] * self.max_envs
        self.previous_info_list = [{}] * self.max_envs
        self.pre_obs = [None] * self.max_envs
    
    @property
    def active_env_count(self) -> int:
        """Return current number of active environments."""
        return self.envs.active_env_count
    
    def scale_up(self, count: int, source_strategy: str = 'best') -> List[int]:
        """
        Add new environments and sync them to existing high performers.
        
        Args:
            count: Number of environments to add
            source_strategy: How to select source environments
                - 'best': Sync all to highest scoring environment
                - 'random': Randomly select from high performers
                - 'round_robin': Distribute across high performers
        
        Returns:
            List of newly added environment IDs
        """
        # 1. Activate new workers in multi-process env
        new_env_ids = self.envs.add_environments(count)
        
        # 2. Expand memory
        self.memory.expand(count)
        
        # 3. Select source environments based on strategy
        source_env_ids = self._select_source_envs(new_env_ids, source_strategy)
        
        # 4. Synchronize using existing mechanism
        self.synchronizer.add_environments(
            new_env_ids=new_env_ids,
            source_env_ids=source_env_ids,
            env_manager=self,
            training_step=self.current_training_step
        )
        
        return new_env_ids
    
    def scale_down(self, count: int) -> List[int]:
        """
        Remove environments from active set.
        
        Args:
            count: Number of environments to remove
            
        Returns:
            List of removed environment IDs
        """
        # 1. Deactivate workers (they remain allocated)
        removed_ids = self.envs.remove_environments(count)
        
        # 2. Shrink memory
        self.memory.shrink(count)
        
        # 3. Update synchronizer
        self.synchronizer.remove_environments(removed_ids)
        
        return removed_ids
    
    def _select_source_envs(self, new_env_ids: List[int], strategy: str) -> List[int]:
        """Select source environments for syncing new environments."""
        scores = {i: self.synchronizer.get_score(i) for i in range(self.active_env_count - len(new_env_ids))}
        max_score = max(scores.values())
        high_performers = [env_id for env_id, score in scores.items() if score == max_score]
        
        if strategy == 'best':
            return [high_performers[0]] * len(new_env_ids)
        elif strategy == 'random':
            import random
            return [random.choice(high_performers) for _ in new_env_ids]
        elif strategy == 'round_robin':
            return [high_performers[i % len(high_performers)] for i in range(len(new_env_ids))]
        else:
            raise ValueError(f"Unknown source_strategy: {strategy}")
```

### 5. TrajectoryCollector Modifications

**File:** `agent_system/multi_turn_rollout/rollout_loop.py`

**Changes Required:**

```python
class TrajectoryCollector:
    def multi_turn_loop(self, gen_batch, actor_rollout_wg, envs, is_train, global_step):
        """
        Modified to handle dynamic environment count.
        
        The batch size from DataLoader may be larger than active_env_count.
        We use masking to handle this discrepancy.
        """
        batch_size = len(gen_batch.batch['input_ids'])
        active_count = envs.active_env_count
        
        # If batch is larger than active envs, we need to handle padding
        if batch_size > active_count:
            # Option 1: Truncate batch to active count
            gen_batch = gen_batch[:active_count]
            
            # Option 2: Use active_mask to track which samples are real
            # active_mask = torch.zeros(batch_size, dtype=torch.bool)
            # active_mask[:active_count] = True
            # gen_batch.batch['active_mask'] = active_mask
        
        # ... rest of loop unchanged
```

---

## Implementation Plan

### Phase 1: Infrastructure (Estimated: 4-6 days)

**Step 1.1: Pre-allocation Support**

- Modify `ARCMultiProcessEnv.__init__` to accept `max_envs` parameter
- Pre-create Ray workers for max capacity
- Add `active_env_count` property
- Modify `step()` and `reset()` to only operate on `active_env_count` workers
- **NEW**: Add worker initialization verification at startup

**Step 1.2: Inactive Worker Handling**

- Add `ARCWorker.ensure_session_valid()` method for session health checks
- Add `ARCWorker.is_ready()` method for initialization verification
- Implement `ARCMultiProcessEnv.activate_worker()` for safe worker activation
- Ensure reset is always called before first use of inactive worker
- **OPTIONAL**: Implement lazy ARCEnv initialization to reduce idle memory

**Step 1.3: Memory Expansion**

- Modify `SimpleMemory.__init__` to accept `max_batch_size` parameter
- Pre-allocate `_data` list to `max_batch_size`
- Add `SimpleMemory.expand()` and `SimpleMemory.shrink()` methods
- Ensure memory operations are O(1) for new slots

**Step 1.4: Synchronizer Updates**

- Add `max_envs` parameter to `EnvironmentSynchronizer.__init__`
- Pre-allocate `_action_sequences`, `_current_scores`, `_current_states` to max capacity
- Implement `add_environments()` method leveraging existing `_synchronize_single_env`
- Implement `remove_environments()` method
- Update `evaluate_sync_policy()` to only consider active environments

### Phase 2: Manager Integration (Estimated: 3-4 days)

**Step 2.1: Environment Manager**

- Add `scale_up()` and `scale_down()` methods to `ARCEnvironmentManager`
- Implement source environment selection strategies
- Handle state list resizing
- Pre-allocate `current_obs`, `current_states`, etc. to `max_envs`
- **NEW**: Integrate session validation into scale_up flow

**Step 2.2: Integration Testing**

- Test scale up from 4 -> 8 environments
- Verify synced environments have identical state
- **NEW**: Test activation of previously inactive workers
- **NEW**: Verify session validity after long idle periods
- Test scale down from 8 -> 4 environments

### Phase 3: Training Loop Integration (Estimated: 2-3 days)

**Step 3.1: Trainer Hooks**

Add scaling hooks to `RayPPOTrainer.fit()`:

```python
def fit(self):
    # ...
    for step in range(total_steps):
        # Hook: Check if scaling is needed
        if self._should_scale_up(step):
            new_count = self._get_scale_up_count(step)
            self.envs.scale_up(new_count)
        
        if self._should_scale_down(step):
            remove_count = self._get_scale_down_count(step)
            self.envs.scale_down(remove_count)
        
        # ... rest of training step
```

**Step 3.2: Batch Size Handling**

- Implement batch truncation or padding for mismatched sizes
- Update advantage computation to handle variable batch sizes

### Phase 4: Configuration and Scheduling (Estimated: 2-3 days)

#### New Configuration Arguments

**1. `enable_dynamic_env` (Boolean)**

Global flag to enable/disable dynamic environment scaling.

```yaml
env:
  enable_dynamic_env: true  # Default: false
```

When `enable_dynamic_env=true`:
- Start with `initial_env_num` active environments
- Double active count each training step: 2 -> 4 -> 8 -> 16 -> ... -> max
- Cap at `max_envs` (= `train_data_size * group_size`, e.g., 128)
- New environments are synced from random existing active environments

When `enable_dynamic_env=false`:
- All `max_envs` workers are active from step 1
- Standard training behavior (no scaling)

**2. `initial_env_num` (Integer)**

Number of active training environments at the first training step.

```yaml
env:
  initial_env_num: 2  # Default: same as max_envs (no scaling)
```

Constraints:
- Must be >= 1
- Must be <= `train_data_size * group_size`
- Should be a power of 2 for clean doubling: 1, 2, 4, 8, 16, 32, 64, 128

#### Exponential Scaling Behavior

When `enable_dynamic_env=true` and `initial_env_num=2`:

| Training Step | Active Envs | New Envs Added | Action |
|---------------|-------------|----------------|--------|
| 1 | 2 | - | Start with 2 |
| 2 | 4 | 2 | Sync env 2,3 from random(0,1) |
| 3 | 8 | 4 | Sync env 4,5,6,7 from random(0-3) |
| 4 | 16 | 8 | Sync env 8-15 from random(0-7) |
| 5 | 32 | 16 | Sync env 16-31 from random(0-15) |
| 6 | 64 | 32 | Sync env 32-63 from random(0-31) |
| 7 | 128 | 64 | Sync env 64-127 from random(0-63) |
| 8+ | 128 | 0 | Max reached, no more scaling |

#### Configuration Examples

**Example 1: Standard exponential growth (recommended)**

```yaml
env:
  enable_dynamic_env: true
  initial_env_num: 2
  # max_envs is derived from train_data_size * group_size = 128
```

**Example 2: Start with more environments**

```yaml
env:
  enable_dynamic_env: true
  initial_env_num: 8  # Start with 8, then 16, 32, 64, 128
```

**Example 3: Disabled (legacy behavior)**

```yaml
env:
  enable_dynamic_env: false
  # initial_env_num is ignored when disabled
```

#### Full Configuration Schema

```yaml
env:
  # Dynamic environment scaling
  enable_dynamic_env: false       # Enable/disable dynamic scaling
  initial_env_num: null           # Initial active envs (null = max_envs)
  
  # Derived from existing config (NOT new arguments)
  # max_envs = train_data_size * group_size (e.g., 128 * 1 = 128)
  
  # Sync configuration (existing)
  enable_sync: true
  sync_score_gap: 1
  sync_strategy: 'random'         # Also used for new env sync source selection
  sync_frequency: 1
```

#### Shell Script Example

```bash
python3 -m verl.trainer.main_ppo \
    ... \
    +env.enable_dynamic_env=true \
    +env.initial_env_num=2 \
    data.train_batch_size=128 \
    env.rollout.n=1 \
    ...
```

### Phase 5: Training Loop Integration (Estimated: 2-3 days)

Integrate dynamic scaling into `RayPPOTrainer.fit()`:

**Step 5.1: Add Scaling Hook in Training Loop**

```python
# verl/trainer/ppo/ray_trainer.py

class RayPPOTrainer:
    def __init__(self, ...):
        # ... existing init ...
        
        # Dynamic environment scaling state
        self.enable_dynamic_env = self.config.env.get('enable_dynamic_env', False)
        self.initial_env_num = self.config.env.get('initial_env_num', None)
        self.max_envs = self.config.data.train_batch_size * self.config.env.rollout.n
        
        if self.enable_dynamic_env:
            if self.initial_env_num is None:
                self.initial_env_num = 2  # Default to 2
            assert self.initial_env_num >= 1, "initial_env_num must be >= 1"
            assert self.initial_env_num <= self.max_envs, \
                f"initial_env_num ({self.initial_env_num}) > max_envs ({self.max_envs})"
            
            # Track current active count
            self.current_active_envs = self.initial_env_num
        else:
            self.current_active_envs = self.max_envs
    
    def _compute_scale_up_count(self, step: int) -> int:
        """
        Compute how many environments to add at this step.
        
        Exponential growth: double each step until max_envs reached.
        
        Returns:
            Number of new environments to add (0 if at max)
        """
        if not self.enable_dynamic_env:
            return 0
        
        if self.current_active_envs >= self.max_envs:
            return 0  # Already at max
        
        # Double the current count
        target_count = min(self.current_active_envs * 2, self.max_envs)
        new_count = target_count - self.current_active_envs
        
        return new_count
    
    def _execute_scale_up(self, count: int):
        """
        Execute scale up: activate new workers and sync them.
        
        Args:
            count: Number of new environments to add
        """
        if count <= 0:
            return
        
        logger.info(
            f"[DYNAMIC_SCALE] Step {self.global_steps}: "
            f"Scaling from {self.current_active_envs} to {self.current_active_envs + count} environments"
        )
        
        # Get new environment IDs
        new_env_ids = list(range(self.current_active_envs, self.current_active_envs + count))
        
        # Select source environments randomly from currently active ones
        import random
        source_env_ids = [
            random.randint(0, self.current_active_envs - 1) 
            for _ in new_env_ids
        ]
        
        # Execute scale up via environment manager
        self.envs.scale_up(
            new_env_ids=new_env_ids,
            source_env_ids=source_env_ids
        )
        
        self.current_active_envs += count
        
        logger.info(
            f"[DYNAMIC_SCALE] Scale up complete: {self.current_active_envs} active environments"
        )
    
    def fit(self):
        # ... existing setup code ...
        
        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                
                # ========== DYNAMIC SCALING HOOK ==========
                if self.global_steps > 1:  # Skip step 1 (already at initial_env_num)
                    scale_up_count = self._compute_scale_up_count(self.global_steps)
                    if scale_up_count > 0:
                        self._execute_scale_up(scale_up_count)
                # ============================================
                
                # ... rest of training step ...
                
                # IMPORTANT: Adjust batch to match current_active_envs
                gen_batch = self._adjust_batch_for_active_envs(gen_batch)
                
                gen_batch_output = self.traj_collector.multi_turn_loop(
                    gen_batch=gen_batch,
                    actor_rollout_wg=self.actor_rollout_wg,
                    envs=self.envs,
                    is_train=True,
                    global_step=self.global_steps,
                )
    
    def _adjust_batch_for_active_envs(self, gen_batch: DataProto) -> DataProto:
        """
        Adjust batch size to match current active environment count.
        
        When dynamic scaling is enabled, the batch from DataLoader has
        size = max_envs, but we only have current_active_envs active.
        
        Strategy: Truncate batch to current_active_envs
        """
        if not self.enable_dynamic_env:
            return gen_batch
        
        batch_size = len(gen_batch.batch['input_ids'])
        if batch_size <= self.current_active_envs:
            return gen_batch  # Batch already fits
        
        # Truncate to active count
        return gen_batch[:self.current_active_envs]
```

**Step 5.2: Validate Configuration on Startup**

```python
# verl/trainer/main_ppo.py

def validate_dynamic_env_config(config):
    """Validate dynamic environment scaling configuration."""
    enable_dynamic_env = config.env.get('enable_dynamic_env', False)
    
    if not enable_dynamic_env:
        return  # Nothing to validate
    
    initial_env_num = config.env.get('initial_env_num', None)
    max_envs = config.data.train_batch_size * config.env.rollout.n
    
    if initial_env_num is not None:
        assert initial_env_num >= 1, \
            f"initial_env_num must be >= 1, got {initial_env_num}"
        assert initial_env_num <= max_envs, \
            f"initial_env_num ({initial_env_num}) > max_envs ({max_envs})"
        
        # Warn if not power of 2
        if initial_env_num & (initial_env_num - 1) != 0:
            logger.warning(
                f"initial_env_num ({initial_env_num}) is not a power of 2. "
                f"Scaling will not be clean exponential growth."
            )
    
    logger.info(
        f"Dynamic environment scaling enabled: "
        f"initial={initial_env_num or 2}, max={max_envs}"
    )
```

---

## API Design

### Public API

```python
# Scale up environments with explicit source mapping (for dynamic scaling)
env_manager.scale_up(
    new_env_ids=[4, 5, 6, 7],  # IDs of newly activated environments
    source_env_ids=[1, 3, 0, 2]  # Source envs to sync from (random selection)
)

# Scale down environments (with scorecard cleanup)
removed_ids = env_manager.scale_down(count=2)
# Returns: [7, 6]  # removed env IDs (from the end)
# Also closes scorecards for deactivated environments

# Query current state
active_count = env_manager.active_env_count
# Returns: 6

# Check if environment is active
is_active = env_manager.is_env_active(env_id=5)
# Returns: True

# Get max environments (pre-allocated workers)
max_envs = env_manager.max_envs
# Returns: 128
```

### Updated ARCEnvironmentManager.scale_up

```python
class ARCEnvironmentManager:
    def scale_up(self, new_env_ids: List[int], source_env_ids: List[int]):
        """
        Activate new environments and sync them to source environments.
        
        This method is called by RayPPOTrainer during dynamic scaling.
        Source envs are selected randomly by the trainer.
        
        Args:
            new_env_ids: List of environment IDs to activate
            source_env_ids: List of source environment IDs to sync from
                           (same length as new_env_ids)
        """
        assert len(new_env_ids) == len(source_env_ids)
        
        for new_id, source_id in zip(new_env_ids, source_env_ids):
            # 1. Activate worker in multi-process env (opens scorecard)
            self.envs.activate_worker(new_id)
            
            # 2. Expand memory for this environment
            self.memory.expand(1)
            
            # 3. Sync to source using existing synchronizer mechanism
            self.synchronizer.add_environments(
                new_env_ids=[new_id],
                source_env_ids=[source_id],
                env_manager=self,
                training_step=self.current_training_step
            )
        
        logger.info(f"Scale up complete: activated envs {new_env_ids}")
```

### Internal Flow for Scale Up

```
scale_up(new_env_ids=[4,5,6,7], source_env_ids=[1,3,0,2])
    |
    +-- For each (new_id=4, source_id=1):
    |       |
    |       +-- envs.activate_worker(4)
    |       |     |
    |       |     +-- worker.ensure_session_valid.remote()
    |       |     +-- worker.reset.remote()  [OPENS SCORECARD]
    |       |
    |       +-- memory.expand(1)
    |       |
    |       +-- synchronizer.add_environments([4], [1])
    |             |
    |             +-- _synchronize_single_env(target=4, source=1)
    |                   |
    |                   +-- reset_single_env(4)  [OPENS NEW SCORECARD]
    |                   +-- replay_actions_on_env(4, source_sequence)
    |                   +-- copy_env_state(1, 4)
    |
    +-- Repeat for (5,3), (6,0), (7,2)
                    |
                    +-- reset_single_env(new_id)
                    +-- memory.clear_single_env(new_id)
                    +-- _synchronize_single_env(new_id, source_id)
                            |
                            +-- replay_actions_on_env(new_id, source_sequence)
                            +-- memory.copy_memory(source_id, new_id)
                            +-- Verify state matches
```

---

## Open Questions

### Q1: DataLoader Batch Size Handling

**Question:** How should we handle the mismatch between DataLoader batch size (fixed at `train_batch_size`) and dynamic `active_env_count`?

**Options:**
- **A) Truncate batch**: Only use first `active_env_count` samples
- **B) Pad results**: Use all samples, pad outputs for inactive envs
- **C) Multiple DataLoaders**: Create new DataLoader when scaling
- **D) Custom Sampler**: Implement sampler that respects current env count

**Current Recommendation:** Option A (truncate) for Phase 1, migrate to D for production.

### Q2: Advantage Computation

**Question:** GRPO/GiGPO normalize advantages across the batch. With dynamic batch sizes, how do we ensure consistent normalization?

**Options:**
- **A) Per-batch normalization**: Normalize within current batch (may cause variance)
- **B) Running statistics**: Maintain EMA of mean/std across steps
- **C) Fixed reference**: Use initial batch size for normalization constants

### Q3: Memory Persistence During Scale Down

**Question:** When scaling down, should we preserve memory/action sequences for potential reactivation?

**Options:**
- **A) Preserve**: Keep data, allow reactivation
- **B) Clear**: Delete data, free memory
- **C) Archive**: Move to cold storage, restore on demand

### Q4: Synchronization Source Selection

**Question:** When adding 4 new environments from 4 existing ones, should all new envs sync to the same source, or distribute across high performers?

**Current Implementation:** Configurable via `source_strategy` parameter.

### Q5: Ray Worker Lifecycle (RESOLVED)

**Question:** Should we actually kill and recreate Ray workers, or keep them allocated but idle?

**Decision: Pre-allocate and keep idle** (Strategy 1)

Based on Ray documentation analysis, we choose pre-allocation because:

1. **Instant scaling**: No worker creation latency (1-5 seconds per worker avoided)
2. **ARC-AGI API ready**: Pre-allocated workers have established API sessions
3. **No resource availability risk**: All resources reserved at start
4. **Simpler error handling**: No creation failures during training

**Trade-off accepted**: Higher initial memory usage (~50-200MB per idle worker)

**Ray documentation references:**
- `ray.kill()` terminates actors immediately but has overhead for recreation
- `ActorPool` pattern uses fixed pools for predictable performance
- Tree-of-actors pattern shows supervisors can create workers, but with latency

See [Ray Worker Strategy Analysis](#ray-worker-strategy-analysis) for full comparison.

---

## Risk Analysis

### High Risk

| Risk | Impact | Mitigation |
|------|--------|------------|
| Training instability from batch size changes | Model divergence | Gradual scaling, learning rate adjustment |
| Memory leaks from orphaned workers | OOM | Explicit cleanup on scale down |
| State inconsistency after sync | Wrong rewards | Extensive verification assertions |

### Medium Risk

| Risk | Impact | Mitigation |
|------|--------|------------|
| Sync overhead slows training | Reduced throughput | Parallel sync, background processing |
| DataLoader/env count mismatch bugs | Crashes | Defensive checks, active masking |
| Pre-allocated worker memory usage | Resource pressure | Set `max_envs` conservatively, monitor memory |

### Low Risk

| Risk | Impact | Mitigation |
|------|--------|------------|
| Idle worker resource waste | Higher costs | Configurable max_envs, Hybrid approach in Phase 2 |
| Complex debugging | Dev slowdown | Comprehensive logging |

### Strategy-Specific Risks

#### Pre-allocation Strategy (Phase 1 - Chosen)

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| Memory exhaustion from max_envs workers | Low | High | Set conservative max_envs, monitor at runtime |
| Idle worker CPU contention | Very Low | Low | Workers use 0.1 CPU when idle |
| Long initialization time | Low | Medium | Parallelize worker creation, show progress |

#### Inactive Worker Risks (Pre-allocation)

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| Stale API sessions on activation | High | Medium | Call `ensure_session_valid()` before first use |
| Expired scorecards in idle workers | High | Medium | Always reset() on activation, never skip |
| Index inconsistency (step/reset assertions) | High | High | Modify assertions to use `active_env_count` |
| Memory structure size mismatch | High | High | Pre-allocate all structures to `max_envs` |
| File descriptor exhaustion | Medium | High | Monitor FD usage, set appropriate ulimits |
| Worker initialization failures | Medium | Medium | Verify all workers at startup, handle failures |
| Synchronizer state not initialized for new envs | Medium | High | Always sync after activation, update tracking |
| HTTP connection pool exhaustion on API | Medium | Medium | Consider lazy session initialization |

#### Dynamic Creation Strategy (Phase 2 - Future)

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| Resource unavailability mid-training | Medium | High | Fall back to existing workers, graceful degradation |
| Creation latency affecting training | Medium | Medium | Background creation, queue scaling requests |
| Worker cleanup failures | Low | Medium | Implement `__ray_shutdown__()`, timeout kill |
| ARC-AGI API rate limits on new connections | Medium | Medium | Connection pooling, gradual ramp-up |

---

## Code Documentation

### Key Methods Reference

#### `EnvironmentSynchronizer._synchronize_single_env`

```
Location: agent_system/environments/synchronizer.py:283-445

Purpose: Synchronize a target environment to match source environment state.

Flow:
1. Deep copy source action sequence (avoid mutations)
2. Reset target environment to initial state
3. Clear target memory
4. Replay all source actions on target
5. Verify score and state match expected values
6. Copy memory from source to target
7. Verify memory is identical
8. Update tracking structures

Used by:
- execute_sync() for regular synchronization
- add_environments() for dynamic scaling (proposed)

Critical invariants:
- Source sequence must not be empty
- Final score/state MUST match source
- Memory must be byte-identical after copy
```

#### `ARCEnvironmentManager.replay_actions_on_env`

```
Location: agent_system/environments/arc_env_manager.py:890-944

Purpose: Replay a sequence of recorded actions on an environment.

Flow:
1. For each action in sequence:
   a. Call step_single_env_with_memory() with replay_step_idx
   b. Sleep to maintain playback_fps (API rate limiting)
2. Return final score and state

Key parameters:
- replay_action_id: Use stored action ID (skip projection)
- replay_action_data: Use stored action data (deterministic)
- record_to_synchronizer: False (avoid duplicate records)
```

#### `SimpleMemory.copy_memory`

```
Location: agent_system/memory/memory.py:186-205

Purpose: Deep copy memory from source to target environment.

Implementation:
- Uses copy.deepcopy to ensure no shared references
- Target memory is completely replaced

Used by:
- ARCEnvironmentManager.copy_env_state()
- Dynamic scaling (proposed)
```

---

## Appendix: File Modification Summary

| File | Type | Changes |
|------|------|---------|
| `agent_system/environments/env_package/arcagi/envs.py` | Modify | Add `max_envs`, `add_environments()`, `remove_environments()` |
| `agent_system/memory/memory.py` | Modify | Add `expand()`, `shrink()` methods |
| `agent_system/environments/synchronizer.py` | Modify | Add `max_envs`, `add_environments()`, `remove_environments()` |
| `agent_system/environments/arc_env_manager.py` | Modify | Add `scale_up()`, `scale_down()`, `_select_source_envs()` |
| `agent_system/multi_turn_rollout/rollout_loop.py` | Modify | Handle dynamic batch sizes |
| `verl/trainer/ppo/ray_trainer.py` | Modify | Add scaling hooks in `fit()` |
| `verl/trainer/ppo/config/ppo_trainer.yaml` | Modify | Add `dynamic_scaling` config section |

---

## Phase 2: Dynamic Worker Creation (Future Enhancement)

If memory constraints or cloud cost optimization become important, consider migrating to **Strategy 3 (Hybrid)** which adds dynamic worker creation beyond the warm pool.

### Implementation Changes for Dynamic Creation

```python
class ARCMultiProcessEnv:
    def add_environments_dynamic(self, count: int) -> List[int]:
        """
        Create new workers dynamically (Phase 2).
        
        Uses ray.remote() to spawn new worker processes.
        Includes error handling for resource unavailability.
        """
        new_env_ids = []
        
        for i in range(count):
            new_id = len(self.workers)
            
            # Create new Ray actor
            worker = ray.remote(**self.resources_per_worker)(ARCWorker)
            actor_handle = worker.remote(self.mode, self.env_kwargs)
            
            # Wait for actor to be ready (verify initialization)
            ray.get(actor_handle.reset.remote(seed=0, skip_reset=False))
            
            self.workers.append(actor_handle)
            new_env_ids.append(new_id)
        
        self.active_env_count = len(self.workers)
        return new_env_ids
    
    def remove_environments_dynamic(self, count: int) -> List[int]:
        """
        Terminate workers dynamically (Phase 2).
        
        Uses ray.kill() to terminate worker processes and free resources.
        """
        removed_ids = []
        
        for i in range(count):
            if len(self.workers) == 0:
                break
            
            removed_id = len(self.workers) - 1
            worker = self.workers.pop()
            
            # Graceful termination attempt, then force kill
            ray.kill(worker)
            
            removed_ids.append(removed_id)
        
        self.active_env_count = len(self.workers)
        return removed_ids
```

### Key Considerations for Dynamic Creation

1. **Worker Initialization Latency**
   - Each new worker takes 1-5 seconds to spawn and initialize
   - ARC-AGI API connection establishment adds ~0.5-2 seconds
   - Consider background creation to avoid blocking training

2. **Resource Availability**
   - Check `ray.available_resources()` before attempting creation
   - Implement retry logic with exponential backoff
   - Gracefully degrade if resources unavailable

3. **Cleanup on Termination**
   - Implement `__ray_shutdown__()` in `ARCWorker` for graceful cleanup
   - Close ARC-AGI API sessions properly
   - Handle in-flight requests during termination

4. **Actor Reference Management**
   - Track actor handles carefully to avoid memory leaks
   - Use weak references where appropriate
   - Ensure terminated actors are removed from all tracking structures

### Ray API for Dynamic Workers

```python
# Check available resources before creating
available = ray.available_resources()
if available.get("CPU", 0) >= num_cpus_needed:
    worker = ARCWorker.remote(mode, env_kwargs)

# Graceful termination with cleanup
@ray.remote
class ARCWorker:
    def __ray_shutdown__(self):
        """Called on graceful termination."""
        if hasattr(self, 'session'):
            self.session.close()
        logger.info(f"Worker cleaned up successfully")

# Force kill (no cleanup, use sparingly)
ray.kill(worker_handle)

# Graceful terminate (calls __ray_shutdown__)
worker_handle.__ray_terminate__.remote()
```

---

## Implementation TODO Checklist

### Critical (Must Have)

| ID | Component | Task | Status |
|----|-----------|------|--------|
| T1 | `ARCEnv` | Add `close_scorecard()` method | TODO |
| T2 | `ARCEnv._open_scorecard` | Call `close_scorecard()` before opening new | TODO |
| T3 | `ARCWorker` | Add `close_scorecard()` remote method | TODO |
| T4 | `ARCMultiProcessEnv` | Add `active_env_count` property | TODO |
| T5 | `ARCMultiProcessEnv` | Add `max_envs` parameter to `__init__` | TODO |
| T6 | `ARCMultiProcessEnv` | Add `activate_worker(env_id)` method | TODO |
| T7 | `ARCMultiProcessEnv` | Modify `step()` to use `active_env_count` | TODO |
| T8 | `ARCMultiProcessEnv` | Modify `reset()` to use `active_env_count` | TODO |
| T9 | `ARCMultiProcessEnv.remove_environments` | Close scorecards before deactivation | TODO |
| T10 | `SimpleMemory` | Add `max_batch_size` to `__init__` | TODO |
| T11 | `SimpleMemory` | Add `expand(count)` method | TODO |
| T12 | `SimpleMemory` | Add `shrink(count)` method | TODO |
| T13 | `EnvironmentSynchronizer` | Add `max_envs` to `__init__` | TODO |
| T14 | `EnvironmentSynchronizer` | Pre-allocate tracking dicts to `max_envs` | TODO |
| T15 | `EnvironmentSynchronizer` | Add `add_environments()` method | TODO |
| T16 | `EnvironmentSynchronizer` | Add `remove_environments()` method | TODO |
| T17 | `ARCEnvironmentManager` | Add `max_envs` to `__init__` | TODO |
| T18 | `ARCEnvironmentManager` | Add `scale_up(new_ids, source_ids)` method | TODO |
| T19 | `ARCEnvironmentManager` | Add `scale_down(count)` method | TODO |
| T20 | `RayPPOTrainer` | Add `enable_dynamic_env` config handling | TODO |
| T21 | `RayPPOTrainer` | Add `initial_env_num` config handling | TODO |
| T22 | `RayPPOTrainer` | Add `_compute_scale_up_count()` method | TODO |
| T23 | `RayPPOTrainer` | Add `_execute_scale_up()` method | TODO |
| T24 | `RayPPOTrainer.fit` | Add dynamic scaling hook before rollout | TODO |
| T25 | `RayPPOTrainer` | Add `_adjust_batch_for_active_envs()` method | TODO |
| T26 | `main_ppo.py` | Add `validate_dynamic_env_config()` function | TODO |

### Important (Should Have)

| ID | Component | Task | Status |
|----|-----------|------|--------|
| T27 | `ARCMultiProcessEnv.__init__` | Verify all workers initialized at startup | TODO |
| T28 | `ARCWorker` | Add `is_ready()` method | TODO |
| T29 | Config Schema | Add `env.enable_dynamic_env` to config | TODO |
| T30 | Config Schema | Add `env.initial_env_num` to config | TODO |
| T31 | Logging | Add dynamic scaling metrics to wandb | TODO |
| T32 | Tests | Unit tests for scale up/down operations | TODO |
| T33 | Tests | Integration test: 2->4->8->16 scaling | TODO |

### Optional (Nice to Have)

| ID | Component | Task | Status |
|----|-----------|------|--------|
| T34 | `ARCWorker` | Lazy ARCEnv initialization | OPTIONAL |
| T35 | `ARCMultiProcessEnv` | Parallel worker activation | OPTIONAL |
| T36 | Scale Down | Preserve memory for reactivation | OPTIONAL |
| T37 | Metrics | Track scaling latency | OPTIONAL |

### File Modification Summary

| File | Changes Required |
|------|------------------|
| `agent_system/environments/env_package/arcagi/envs.py` | T1, T2, T3, T4, T5, T6, T7, T8, T9, T27, T28, T34, T35 |
| `agent_system/memory/memory.py` | T10, T11, T12, T36 |
| `agent_system/environments/synchronizer.py` | T13, T14, T15, T16 |
| `agent_system/environments/arc_env_manager.py` | T17, T18, T19 |
| `verl/trainer/ppo/ray_trainer.py` | T20, T21, T22, T23, T24, T25, T31, T37 |
| `verl/trainer/main_ppo.py` | T26 |
| `verl/trainer/ppo/config/ppo_trainer.yaml` | T29, T30 |

---

*Document Version: 1.4*
*Last Updated: 2025-12-20*
*Author: verl-agent team*

*Changes in 1.4:*
- Added REQUIRED scorecard close feature for scale down operations
- Added `enable_dynamic_env` configuration argument
- Added `initial_env_num` configuration argument
- Added exponential scaling behavior (2 -> 4 -> 8 -> 16 -> ... -> max)
- Added Phase 5: Training Loop Integration with detailed implementation
- Updated Phase 4 with new configuration schema and examples
- Updated Public API with new `scale_up(new_env_ids, source_env_ids)` signature
- Added comprehensive Implementation TODO Checklist (37 tasks across 7 files)
- Added File Modification Summary table

*Changes in 1.3:*
- Added detailed "Sync Flow Analysis: HTTP Sessions and Scorecards" section
- Verified no duplicate HTTP/session/scorecard operations during sync
- Verified no missing HTTP/session/scorecard operations during sync
- Identified minor issue: orphaned scorecards not closed (with optional fix)
- Updated Problem 1 (API Session State) based on user clarification that timeouts/expiry are not concerns
- Added "Sync Flow: Session/Scorecard Correctness Summary" table
- Updated Pre-allocation Checklist to reflect findings

*Changes in 1.2:*
- Added comprehensive Inactive Worker Analysis section (Section 2)
- Identified 6 potential problems with pre-allocated inactive workers
- Added detailed mitigation strategies for each problem
- Updated ARCMultiProcessEnv modifications with session validation and worker activation
- Added ARCWorker extensions (ensure_session_valid, is_ready, _test_session_health)
- Updated implementation plan with inactive worker handling steps
- Added Inactive Worker Risks to Risk Analysis
- Updated Table of Contents

*Changes in 1.1: Added Ray Worker Strategy Analysis, resolved Q5, added Phase 2 dynamic creation plan*

