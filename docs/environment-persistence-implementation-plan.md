# Environment Persistence Implementation Plan

## Executive Summary

**Goal**: Enable training to continue across steps by reusing the same 64 parallel environments without re-initializing from scratch.

**Current Behavior**: Each training step calls `reset()` which opens new scorecard sessions and resets game state to initial condition.

**New Behavior** (when `enable_persistence=True`):
- Training Step 1: Normal reset (open scorecard + RESET API call)
- Training Step 2+: Skip reset (return current state, no API calls)
- Memory: Accumulated across training steps
- Environment state: Continues from previous step's final state

**Key Changes**:
1. Add `skip_reset` parameter throughout reset chain
2. Add `persistence_enabled` flag to track feature state
3. Add `first_reset_done` flag to track initialization
4. Modify memory reset to preserve history when persisting
5. Remove/disable ActionRecorder when persistence enabled

**Backward Compatibility**: Default `enable_persistence=false` maintains current behavior.

## Overview

Enable training to continue across steps by reusing the same 64 parallel environments without re-initializing from scratch. When persistence is enabled, environments maintain their state across training steps instead of resetting to the initial game state.

## Current Data Flow

```
Trainer (main_ppo.py)
  └─> TrajectoryCollector.multi_turn_loop() [called once per training step]
       └─> vanilla_multi_turn_loop() OR dynamic_multi_turn_loop()
            └─> ARCEnvironmentManager.reset()  [ALWAYS called at loop start]
                 ├─> ARCMultiProcessEnv.reset()
                 │    └─> ARCWorker.reset() [Ray remote, 64 parallel]
                 │         └─> ARCEnv.reset()
                 │              ├─> _open_scorecard()  [Creates new session]
                 │              └─> POST /api/cmd/RESET [Resets game state]
                 └─> SimpleMemory.reset() [Clears history]
```

## Desired Behavior with Persistence

**Training Step 1:**
- Normal reset: Open scorecard + RESET game
- Run rollouts, collect trajectories
- Environments end in various states (some done, some mid-game)

**Training Step 2+:**
- Skip reset: Reuse existing `card_id`, `current_guid`, `current_frame`
- Continue from wherever each environment left off
- Run new rollouts from current states
- Memory persists across steps

## Implementation Approach

### Phase 1: Core Persistence Flag

**1. ARCEnv (envs.py)**
```python
# Add to __init__
self.persistence_enabled = False
self.first_reset_done = False

# Modify reset() method
def reset(self, seed=None, skip_reset=False):
    if skip_reset and self.first_reset_done and self.persistence_enabled:
        # Skip API calls, return current state
        obs = self.render(self.mode)
        info = {current state info}
        return obs, info
    else:
        # Normal reset flow (existing code)
        self.card_id = self._open_scorecard()
        # ... rest of reset
        self.first_reset_done = True
```

**2. ARCWorker (envs.py)**
```python
def reset(self, seed_for_reset, skip_reset=False):
    obs, info = self.env.reset(seed=seed_for_reset, skip_reset=skip_reset)
    return obs, info
```

**3. ARCMultiProcessEnv (envs.py)**
```python
def __init__(self, ..., persistence_enabled=False):
    self.persistence_enabled = persistence_enabled
    # ... existing code

def reset(self, skip_reset=False):
    # ... existing code
    futures = []
    for i, worker in enumerate(self.workers):
        future = worker.reset.remote(seeds[i], skip_reset=skip_reset)
        futures.append(future)
    # ... existing code
```

**4. ARCEnvironmentManager (arc_env_manager.py)**
```python
def __init__(self, envs, projection_f, config):
    # ... existing code
    self.persistence_enabled = config.env.get('enable_persistence', False)
    self.first_reset_done = False

def reset(self, kwargs):
    skip_reset = self.persistence_enabled and self.first_reset_done
    
    obs_list, info_list = self.envs.reset(skip_reset=skip_reset)
    
    # CRITICAL: Only reset memory on first reset
    if not skip_reset:
        self.memory.reset(batch_size=len(obs_list))
    
    # ... rest of reset logic
    self.first_reset_done = True
```

### Phase 2: Configuration

**Add to config file:**
```yaml
env:
  enable_persistence: false  # Default: disabled for backward compatibility
```

**Note**: No need for `persistence_reset_on_done` since terminal states are not specially handled (Decision 1)

### Phase 3: ActionRecorder Cleanup

**Remove ActionRecorder when persistence is enabled** (Decision 4)

```python
# In TrajectoryCollector.__init__ (rollout_loop.py)
def __init__(self, config, tokenizer: PreTrainedTokenizer, processor=None):
    # ... existing code
    
    enable_persistence = self.config.env.get('enable_persistence', False)
    if enable_persistence:
        self.action_recorder = None
        logger.info("Environment persistence: enabled (ActionRecorder disabled)")
    else:
        self.action_recorder = ActionRecorder()
        logger.info("Environment persistence: disabled (ActionRecorder enabled)")

# In vanilla_multi_turn_loop (rollout_loop.py)
# Remove or skip ActionRecorder recording when persistence is enabled:
if self.action_recorder is not None:
    executed_actions = batch.non_tensor_batch['executed_actions']
    for env_idx in range(batch_size):
        self.action_recorder.record(env_idx, executed_actions[env_idx])
```

### Phase 4: Memory Persistence

**SimpleMemory (memory.py)**
```python
def reset(self, batch_size: int, clear_history=True):
    """
    Reset memory, optionally preserving history.
    
    Args:
        batch_size: Number of parallel environments
        clear_history: If False, preserve existing history (for persistence)
    """
    if clear_history:
        if self._data is not None:
            self._data.clear()
        self._data = [[] for _ in range(batch_size)]
    else:
        # Verify batch size matches
        if self._data is None or len(self._data) != batch_size:
            raise ValueError(f"Cannot preserve history: batch_size mismatch")
    
    self.batch_size = batch_size
    self.keys = self.keys if not clear_history else None
```

## Implementation Checklist

### Tier 1: Core Persistence in ARCEnv (envs.py)
- [ ] Add `persistence_enabled` parameter to `ARCEnv.__init__`
- [ ] Add `first_reset_done` instance variable to `ARCEnv.__init__`
- [ ] Add `skip_reset` parameter to `ARCEnv.reset()`
- [ ] Implement conditional reset logic in `ARCEnv.reset()`:
  - [ ] If `skip_reset=True` and `first_reset_done=True` and `persistence_enabled=True`: skip API calls
  - [ ] Else: perform normal reset (open scorecard + RESET)
  - [ ] Set `first_reset_done=True` after first successful reset

### Tier 2: Propagate skip_reset Through Layers
- [ ] Update `ARCWorker.reset()` to accept and pass `skip_reset` parameter
- [ ] Update `ARCMultiProcessEnv.__init__()` to accept `persistence_enabled` parameter
- [ ] Update `ARCMultiProcessEnv.reset()` to accept and pass `skip_reset` parameter to workers

### Tier 3: Environment Manager Integration (arc_env_manager.py)
- [ ] Add `self.persistence_enabled` to `ARCEnvironmentManager.__init__`
- [ ] Add `self.first_reset_done` to `ARCEnvironmentManager.__init__`
- [ ] Update `ARCEnvironmentManager.reset()`:
  - [ ] Determine `skip_reset = self.persistence_enabled and self.first_reset_done`
  - [ ] Call `self.envs.reset(skip_reset=skip_reset)`
  - [ ] Only call `self.memory.reset()` if NOT skipping reset
  - [ ] Set `self.first_reset_done = True` after reset

### Tier 4: Memory Persistence (memory.py)
- [ ] Add `clear_history` parameter to `SimpleMemory.reset()`
- [ ] Implement conditional clearing logic:
  - [ ] If `clear_history=True`: clear and reinitialize (current behavior)
  - [ ] If `clear_history=False`: verify batch_size matches, preserve data
- [ ] Update `ARCEnvironmentManager.reset()` to call `memory.reset(clear_history=False)` when persisting

### Tier 5: ActionRecorder Cleanup (rollout_loop.py)
- [ ] Update `TrajectoryCollector.__init__()`:
  - [ ] Check `enable_persistence` flag
  - [ ] Set `self.action_recorder = None` if persistence enabled
  - [ ] Set `self.action_recorder = ActionRecorder()` if persistence disabled
- [ ] Update `vanilla_multi_turn_loop()`:
  - [ ] Wrap ActionRecorder recording in `if self.action_recorder is not None:`

### Tier 6: Configuration
- [ ] Add `enable_persistence: false` to config schema
- [ ] Pass `persistence_enabled` through initialization chain:
  - [ ] Config -> make_envs() -> ARCMultiProcessEnv -> ARCWorker -> ARCEnv

### Tier 7: Testing & Validation
- [ ] Test persistence disabled (backward compatibility)
- [ ] Test persistence enabled across multiple training steps
- [ ] Test memory preservation across steps
- [ ] Verify environment state continuity (scores don't reset)
- [ ] Verify no API session leaks with long-running persistence

## Key Design Decisions (FINALIZED)

### Decision 1: Terminal State Handling
When an environment reaches a terminal state (WIN/GAME_OVER) during persistence mode:
- **CHOSEN**: No special handling
- **Behavior**: Environments that reach terminal state remain in that state
- **Implication**: These environments will continue to exist but won't generate meaningful training data until next full reset
- **Implementation**: No additional code needed beyond basic persistence

### Decision 2: Memory Behavior
When persistence is enabled:
- **CHOSEN**: Preserve memory but respect `history_length` limit (existing behavior)
- **Behavior**: Memory accumulates across training steps but fetch() still returns only last N steps
- **Implication**: Existing truncation logic continues to work, prevents unbounded growth in prompts
- **Implementation**: Memory persists but no changes to fetch() logic needed

### Decision 3: First Training Step
Should the very first training step:
- **CHOSEN**: Check if environments exist from previous run and continue
- **Behavior**: If `persistence_enabled=True`, environments continue from their current state even on first call
- **Implication**: After initial session setup, all subsequent training steps reuse environment state
- **Implementation**: Track `first_reset_done` flag, skip reset on all calls after initialization

### Decision 4: ActionRecorder Integration
The existing `ActionRecorder` tracks actions across steps:
- **CHOSEN**: Remove it since persistence makes replay unnecessary
- **Behavior**: With persistence, environments maintain their own state via API
- **Implication**: ActionRecorder code can be removed or disabled when persistence is enabled
- **Implementation**: Remove ActionRecorder instantiation and recording calls from TrajectoryCollector

### Decision 5: Validation/Error Handling
What should happen if environments become desynchronized:
- **CHOSEN**: Trust API state, no validation
- **Behavior**: Assume API server maintains correct state for each session
- **Implication**: Simpler implementation, rely on API correctness
- **Implementation**: No validation code needed

## Potential Implementation Issues & Solutions

### Issue 1: Initial Reset Behavior (Decision 3)
**Problem**: Decision 3 says "check if environments exist from previous run and continue", but the first training step needs environments to be initialized.

**Solution**: 
- First call to `ARCEnvironmentManager.reset()` MUST do a full reset (create sessions)
- `first_reset_done` flag starts as `False`, so first reset always executes normally
- Subsequent resets check `first_reset_done` flag and skip if persistence enabled
- This ensures clean initialization on startup while enabling persistence afterward

### Issue 2: Memory Batch Size Validation
**Problem**: If `SimpleMemory.reset(clear_history=False)` is called but batch_size changed, memory data structure is invalid.

**Solution**:
```python
def reset(self, batch_size: int, clear_history=True):
    if clear_history:
        # Normal reset
        if self._data is not None:
            self._data.clear()
        self._data = [[] for _ in range(batch_size)]
        self.batch_size = batch_size
        self.keys = None
    else:
        # Persistence mode - verify batch size hasn't changed
        if self._data is None:
            # First reset - initialize normally
            self._data = [[] for _ in range(batch_size)]
            self.batch_size = batch_size
        else:
            # Subsequent reset - validate batch size
            if len(self._data) != batch_size:
                raise ValueError(
                    f"Cannot preserve history: batch_size mismatch. "
                    f"Expected {len(self._data)}, got {batch_size}"
                )
```

### Issue 3: ARCEnv State After Skipped Reset
**Problem**: When `skip_reset=True`, `ARCEnv.reset()` should return current state without modifying anything.

**Current State Variables to Preserve**:
- `self.card_id` - Session identifier
- `self.current_guid` - Current game state GUID
- `self.current_frame` - Current frame data

**Solution**:
```python
def reset(self, seed=None, skip_reset=False):
    if skip_reset and self.first_reset_done and self.persistence_enabled:
        # Return current state without API calls
        obs = self.render(self.mode)
        
        # Build info from current frame
        frame = ARCFrameData.from_dict(self.current_frame)
        info = {
            "game_id": self.game_id,
            "guid": self.current_guid,
            "score": frame.score,
            "state": frame.state,
            "won": frame.state == "WIN"
        }
        return obs, info
    else:
        # Normal reset (existing code)
        self.card_id = self._open_scorecard()
        # ... rest of reset
        self.first_reset_done = True
        return obs, info
```

### Issue 4: Terminal State Accumulation
**Problem**: With no terminal state handling (Decision 1), environments that finish early will accumulate and eventually all 64 will be in terminal state.

**Analysis**:
- This is acceptable based on Decision 1 (no special handling)
- Training will naturally become less efficient as more envs reach terminal state
- User may want to manually reset all environments periodically by toggling `enable_persistence` off and on
- OR: Could add a config option `persistence_auto_reset_all_after_N_steps` for future enhancement

**No immediate action needed** - document this as expected behavior

### Issue 5: ARCEnvironmentManager Pre-Observation Tracking
**Problem**: `ARCEnvironmentManager` tracks `self.pre_obs` for memory storage. With persistence, this state persists across training steps.

**Current Code**:
```python
# In reset():
self.pre_obs = self._build_text_only_obs(obs_list, info_list)  # or component context

# In step():
self._store_memory_based_on_mode(text_actions, self.pre_obs, ...)
self.pre_obs = self._build_text_only_obs(next_obs_list, info_list)  # Update for next step
```

**Analysis**: This should work correctly with persistence:
- First training step: reset() sets initial `pre_obs`, step() uses it
- Second training step: reset(skip=True) does NOT reset `pre_obs`, step() continues using last value
- This maintains correct (obs, action) pairing across training steps

**No changes needed** - existing logic is compatible

### Issue 6: Configuration Propagation Path
**Problem**: Need to ensure `enable_persistence` reaches all layers.

**Actual Propagation Path** (verified from code):
```
Config (yaml/hydra) - env.enable_persistence
  -> main_ppo.py (config object)
  -> make_envs(config) [agent_system/environments/env_manager.py:608-705]
      Lines 670-705: ARC environment creation
      env_kwargs = {'game_id': game_id, ...}
      ADD: env_kwargs['persistence_enabled'] = config.env.get('enable_persistence', False)
  -> build_arc_envs(..., env_kwargs=env_kwargs) [envs.py:708-715]
  -> ARCMultiProcessEnv(..., env_kwargs=env_kwargs) [envs.py:533-575]
      Line 566: if env_kwargs is None: env_kwargs = {}
      Passes env_kwargs to ARCWorker
  -> ARCWorker(..., env_kwargs) [envs.py:506-531]
      Line 513: self.env = ARCEnv(mode, **env_kwargs)
  -> ARCEnv(..., **env_kwargs) [envs.py:83-135]
      ADD: persistence_enabled=False in kwargs
```

**Implementation**:
1. In `make_envs()` (env_manager.py), add to env_kwargs:
```python
# After line 677: env_kwargs = {'game_id': game_id}
if 'enable_persistence' in config.env:
    env_kwargs['persistence_enabled'] = config.env.enable_persistence
```

2. In `ARCEnv.__init__()` (envs.py), extract from kwargs:
```python
# After line 96: BaseDiscreteActionEnv.__init__(self)
self.persistence_enabled = kwargs.get('persistence_enabled', False)
self.first_reset_done = False
```

## Testing Strategy

### Unit Tests
1. Test `ARCEnv.reset(skip_reset=True)` returns current state without API calls
2. Test `ARCEnv.reset(skip_reset=False)` performs full reset
3. Test `SimpleMemory.reset(clear_history=False)` preserves data
4. Test `SimpleMemory.reset(clear_history=False)` raises error on batch_size mismatch

### Integration Tests
1. Run 2 training steps with persistence disabled (baseline behavior)
2. Run 2 training steps with persistence enabled, verify:
   - Environments continue from previous state (scores don't reset to 0)
   - Memory accumulates across steps (history length increases)
   - No duplicate scorecard creation (only 1 card_id per environment)
3. Test terminal state handling:
   - Environment reaches WIN/GAME_OVER in step 1
   - Verify it stays in terminal state in step 2
   - Verify no errors or crashes

### Validation Metrics
- Environment state continuity (score should not reset to 0 between training steps)
- Memory accumulation (history length grows across steps)
- API session stability (no connection leaks, no duplicate scorecards)
- ActionRecorder disabled when persistence enabled

## Files to Modify (with Specific Line Numbers)

### 1. `agent_system/environments/env_package/arcagi/envs.py`
**ARCEnv class (lines 41-504)**:
- Line 83-95: `__init__()` - Add `persistence_enabled` and `first_reset_done` parameters
- Line 244-288: `reset()` - Add `skip_reset` parameter and conditional logic

**ARCWorker class (lines 506-531)**:
- Line 521-526: `reset()` - Add `skip_reset` parameter

**ARCMultiProcessEnv class (lines 533-659)**:
- Line 607-635: `reset()` - Add `skip_reset` parameter

### 2. `agent_system/environments/arc_env_manager.py`
**ARCEnvironmentManager class (lines 24-475)**:
- Line 30-51: `__init__()` - Add `self.persistence_enabled` and `self.first_reset_done`
- Line 53-85: `reset()` - Add conditional memory reset and skip_reset logic

### 3. `agent_system/memory/memory.py`
**SimpleMemory class (lines 19-110)**:
- Line 35-40: `reset()` - Add `clear_history` parameter with conditional logic

### 4. `agent_system/multi_turn_rollout/rollout_loop.py`
**TrajectoryCollector class (lines 97-1039)**:
- Line 98-117: `__init__()` - Conditional ActionRecorder instantiation
- Line 799-803: `vanilla_multi_turn_loop()` - Conditional ActionRecorder recording

### 5. `agent_system/environments/env_manager.py`
**make_envs function (lines 608-706)**:
- Line 670-705: ARC environment creation - Add `persistence_enabled` to `env_kwargs`

### 6. Config files
- Add `env.enable_persistence: false` to configuration schema

## Critical Implementation Details

### ARCEnv.reset() Logic Flow
```python
def reset(self, seed=None, skip_reset=False):
    # NEW: Check if we should skip reset
    if skip_reset and self.first_reset_done and self.persistence_enabled:
        # Persistence path: return current state
        obs = self.render(self.mode)
        frame = ARCFrameData.from_dict(self.current_frame)
        info = {
            "game_id": self.game_id,
            "guid": self.current_guid,
            "score": frame.score,
            "state": frame.state,
            "won": frame.state == "WIN"
        }
        return obs, info
    
    # Normal reset path (existing code)
    self.card_id = self._open_scorecard()
    reset_data = {"game_id": self.game_id, "card_id": self.card_id}
    response = self.session.post(f"{self.root_url}/api/cmd/RESET", json=reset_data, timeout=10)
    # ... rest of existing reset logic
    self.first_reset_done = True  # NEW: Track that first reset is complete
    return obs, info
```

### ARCEnvironmentManager.reset() Logic Flow
```python
def reset(self, kwargs):
    # NEW: Determine if we should skip reset
    skip_reset = self.persistence_enabled and self.first_reset_done
    
    # Call environment reset with skip flag
    obs_list, info_list = self.envs.reset(skip_reset=skip_reset)
    
    # NEW: Only reset memory if NOT persisting
    if not skip_reset:
        self.memory.reset(batch_size=len(obs_list))
    # ELSE: Memory persists with existing data
    
    # Rest of existing reset logic...
    # (initial_reset_done handling, pre_obs setup, etc.)
    
    self.first_reset_done = True  # NEW: Track that first reset is complete
    return observations, info_list
```

### Memory State Across Training Steps
```
Training Step 1 (first_reset_done=False):
- ARCEnvironmentManager.reset(skip_reset=False)
  - SimpleMemory.reset(batch_size=64, clear_history=True)  # Creates new memory
- Run rollouts, memory accumulates: [step1, step2, step3, ...]

Training Step 2 (first_reset_done=True, persistence_enabled=True):
- ARCEnvironmentManager.reset(skip_reset=True)
  - SimpleMemory is NOT reset (no call to memory.reset())
  - Memory still contains: [step1, step2, step3, ...]
- Run rollouts, memory continues accumulating: [step1, step2, step3, step4, step5, ...]

Training Step 3:
- Memory continues growing: [step1, step2, ..., step7, step8, ...]
- fetch(history_length=5) still returns only last 5 steps
```

### Expected Behavior Summary

| Scenario | First Reset | Second Reset | Memory | Environment State |
|----------|-------------|--------------|--------|-------------------|
| Persistence OFF (default) | Full reset (API calls) | Full reset (API calls) | Cleared each step | Always starts from initial game state |
| Persistence ON | Full reset (API calls) | Skipped (return current) | Preserved across steps | Continues from previous step's final state |

## Backward Compatibility

All changes must be backward compatible:
- Default `enable_persistence=False` maintains current behavior
- All new parameters have sensible defaults (`skip_reset=False`, `clear_history=True`)
- No breaking changes to existing APIs
- Existing code works unchanged when persistence is disabled

## Next Steps

After this planning document is reviewed and approved:
1. Search for `make_envs()` function to verify config propagation path
2. Implement changes in order: Tier 1 -> Tier 2 -> ... -> Tier 7
3. Test each tier before moving to the next
4. Create unit tests for new functionality
5. Run integration tests with real training runs

