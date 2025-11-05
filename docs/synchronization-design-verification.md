# Environment Synchronization Design - Verification Checklist

## Code Reference Verification

### 1. ARCEnvironmentManager.step() - Memory Recording

**Design Doc Claims** (line 1087):
> When replaying actions, `ARCEnvironmentManager.step()` is called
> `step()` automatically calls `self._store_memory_based_on_mode()` (line 128)

**Actual Code** (`arc_env_manager.py` line 128):
```python
self._store_memory_based_on_mode(text_actions, self.pre_obs, self.current_obs, next_obs_list)
```
✅ **VERIFIED** - Line 128 is correct, memory recording happens automatically in step()

### 2. Success Evaluator Location

**Design Doc Claims** (line 300):
> Location: `TrajectoryCollector.vanilla_multi_turn_loop()` after line 868

**Actual Code** (`rollout_loop.py` line 868):
```python
success: Dict[str, np.ndarray] = envs.success_evaluator(...)
```
✅ **VERIFIED** - Line 868 is correct

### 3. ARCEnv.reset() Persistence Logic

**Design Doc References**: Lines 255-324 in envs.py

**Actual Code** (`envs.py` lines 255-324):
```python
def reset(self, seed=None, skip_reset=False):
    if skip_reset and self.first_reset_done and self.persistence_enabled:
        # Skip API calls, return current state
        ...
    # Normal reset path
    self.card_id = self._open_scorecard()
    ...
```
✅ **VERIFIED** - Persistence logic exists as documented

### 4. ARCEnv.__init__() Persistence Flag

**Design Doc Claims**: persistence_enabled extracted from kwargs

**Actual Code** (`envs.py` lines 106-107):
```python
self.persistence_enabled = kwargs.get('persistence_enabled', False)
self.first_reset_done = False
```
✅ **VERIFIED** - Matches design

### 5. ARCFrameData Structure

**Design Doc Uses**: `ARCFrameData.from_dict(self.current_frame)`

**Actual Code** (`envs.py` lines 20-38):
```python
@dataclass
class ARCFrameData:
    game_id: str = ""
    frame: List[List[int]] = field(default_factory=list)
    state: str = "NOT_PLAYED"
    score: int = 0
    guid: Optional[str] = None
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ARCFrameData':
        ...
```
✅ **VERIFIED** - ARCFrameData has score and state fields as needed

### 6. Info Dict Structure

**Design Doc Assumes**: `info['score']` and `info['state']` exist

**Actual Code** (`envs.py` lines 425-434):
```python
info = {
    "action_is_effective": True,
    "won": frame.state == "WIN",
    "is_action_valid": True,
    "score": frame.score,
    "state": frame.state,
    "score_change": score_change,
    ...
}
```
✅ **VERIFIED** - Both score and state are in info dict

### 7. SimpleMemory Structure

**Design Doc Assumes**: `self._data` is list of lists

**Actual Code** (`memory.py` lines 23-40):
```python
def __init__(self):
    self._data = None
    ...

def reset(self, batch_size: int):
    if self._data is not None:
        self._data.clear()
    self._data = [[] for _ in range(batch_size)]  # List of lists
    ...
```
✅ **VERIFIED** - Structure matches, can add clear_single_env() method

## Design Assumptions Verification

### Assumption 1: Ray Workers Are Addressable

**Design Needs**: `self.workers[env_id].step.remote()`

**Actual Code** (`envs.py` lines 573-578, 636-651):
```python
class ARCMultiProcessEnv:
    def __init__(self, ...):
        self.workers = []
        for i in range(self.num_processes):
            worker = env_worker.remote(self.mode, env_kwargs)
            self.workers.append(worker)  # ← workers is a list
```
✅ **VERIFIED** - Workers can be indexed by env_id

### Assumption 2: Actions Can Be Replayed

**Design Needs**: Action replay produces same score

**Analysis**:
- Each action is deterministic given same initial state
- ARC-AGI API should be deterministic for same game_id + action sequence
- If not deterministic, retry logic handles it
⚠️ **NEEDS TESTING** - API determinism must be verified empirically

### Assumption 3: Memory Recording Works Transparently

**Design Claims**: Calling step() automatically records to memory

**Actual Flow**:
```
step_single_env(env_id, action, action_data)
  → ARCWorker.step.remote()
  → ARCEnv.step()
  → Returns (obs, reward, done, info)
  
BUT: This bypasses ARCEnvironmentManager.step()!
Memory recording happens in ARCEnvironmentManager.step()!
```
❌ **ISSUE FOUND** - Need wrapper to ensure memory recording

**Solution**: Must call through ARCEnvironmentManager, not directly to ARCMultiProcessEnv

### Assumption 4: Training Step Counter Available

**Design Needs**: Pass `training_step` to record_action()

**Current Code**: TrajectoryCollector doesn't track global_step internally

**Solution**: Pass from RayPPOTrainer via method parameter or store in env_manager
✓ **SOLVABLE** - Can pass as parameter

## Critical Implementation Issues

### Issue 1: Memory Recording During Single-Env Step

**Problem**: 
- Design assumes memory records automatically during replay
- But single-env step bypasses ARCEnvironmentManager.step()
- Memory recording happens in ARCEnvironmentManager.step() line 128

**Solution**:
Add wrapper in ARCEnvironmentManager:
```python
def step_single_env(self, env_id, text_action):
    """
    Step a single environment and record to memory.
    
    Used during synchronization replay.
    """
    # Project action
    actions, valids, action_data_list = self.projection_f([text_action])
    
    # Execute on single env
    obs, reward, done, info = self.envs.step_single_env(
        env_id, actions[0], action_data_list[0]
    )
    
    # Record to memory (manual since we didn't go through full step())
    # Need to handle single-env memory recording
    ...
```

### Issue 2: Tracking Scores Before Actions

**Problem**: 
- Design needs `score_before` for each action
- Current code doesn't track this

**Solution**:
ARCEnvironmentManager needs to track previous info states:
```python
def __init__(self, ...):
    ...
    self.previous_info_list = []  # NEW: Track previous step's info

def step(self, text_actions):
    # Store scores before stepping
    scores_before = [info['score'] for info in self.previous_info_list]
    
    ...step execution...
    
    # Record to synchronizer with scores_before
    if self.synchronizer:
        for i in range(len(text_actions)):
            self.synchronizer.record_action(..., score_before=scores_before[i], ...)
    
    # Update for next step
    self.previous_info_list = info_list
```

### Issue 3: Training Step Counter Propagation

**Problem**: ARCEnvironmentManager doesn't know current global_step

**Solution Options**:
A. Pass global_step as parameter to step()
B. Store global_step in ARCEnvironmentManager (set by trainer)
C. Pass via env kwargs

**Recommendation**: Option B (store in env_manager, updated by trainer)

## Configuration Schema Verification

### Required Config Parameters

All parameters are well-defined:
✅ `enable_sync` (bool)
✅ `sync_score_gap` (int)
✅ `sync_strategy` (str: 'random', 'best_only', 'round_robin')
✅ `sync_frequency` (int)
✅ `sync_verify` (bool)
✅ `sync_max_retries` (int)
✅ `sync_keep_history_steps` (int)

### Dependency Validation

✅ `enable_sync=True` requires `enable_persistence=True`
✅ Both documented in compatibility matrix

## API Extensions Verification

### New Methods Needed

**In ARCMultiProcessEnv** (envs.py):
1. ✅ `reset_single_env(env_id)` - Feasible (call workers[env_id].reset.remote())
2. ✅ `step_single_env(env_id, action, action_data)` - Feasible (call workers[env_id].step.remote())

**In ARCEnv** (envs.py):
3. ✅ `get_current_score()` - Feasible (read from self.current_frame)
4. ✅ `get_current_state()` - Feasible (read from self.current_frame)

**In ARCWorker** (envs.py):
5. ✅ No changes needed (existing step() and reset() work)

**In SimpleMemory** (memory.py):
6. ✅ `clear_single_env(env_id)` - Feasible (self._data[env_id] = [])

**In ARCEnvironmentManager** (arc_env_manager.py):
7. ⚠️ `step_single_env(env_id, text_action)` - NEW wrapper needed for memory recording
8. ⚠️ Track previous_info_list - NEW instance variable needed
9. ⚠️ Store global_step - NEW instance variable needed

## Data Flow Verification

### Action Recording Flow

```
1. ARCEnvironmentManager.step() called with text_actions
2. Actions projected and executed
3. Results returned (obs, reward, done, info)
4. Memory recorded automatically (line 128)
5. [NEW] Synchronizer.record_action() called with action + scores
```
✅ **FEASIBLE** - All data available at this point

### Synchronization Flow

```
1. Trainer calls synchronizer.evaluate_sync_policy()
   ├─ Reads current_scores from synchronizer
   └─ Returns sync_mapping {target_id: source_id}

2. Trainer calls synchronizer.execute_sync(sync_mapping, env_manager)
   For each (target, source):
   ├─ Get source's action_sequence
   ├─ Reset target env (via env_manager.envs.reset_single_env())
   ├─ Clear target's memory (via env_manager.memory.clear_single_env())
   ├─ Replay actions:
   │  └─ For each action:
   │     ├─ Call env_manager.step_single_env() [NEW METHOD]
   │     └─ Memory records automatically
   └─ Verify score and state match

3. Trainer proceeds with next rollout
   ├─ Synced envs have fresh memory from replay
   └─ Non-synced envs use persistence
```
⚠️ **NEEDS** - step_single_env() wrapper in ARCEnvironmentManager

## Compatibility Verification

### Backward Compatibility

**Default Config**:
```yaml
env:
  enable_sync: false
```
✅ **VERIFIED** - No changes if disabled

**With Persistence Only**:
```yaml
env:
  enable_persistence: true
  enable_sync: false
```
✅ **VERIFIED** - Current implementation continues to work

**Full Feature**:
```yaml
env:
  enable_persistence: true
  enable_sync: true
  sync_score_gap: 2
```
✅ **REQUIRES** - New implementation

## Critical Path Review

### Must Implement:
1. ✅ EnvironmentSynchronizer class (synchronizer.py)
2. ✅ ActionRecord, SyncRecord dataclasses
3. ✅ Single-env operations in ARCMultiProcessEnv
4. ✅ Score/state getters in ARCEnv
5. ⚠️ step_single_env() wrapper in ARCEnvironmentManager (CRITICAL)
6. ✅ clear_single_env() in SimpleMemory
7. ⚠️ Track previous_info_list in ARCEnvironmentManager (for score_before)
8. ⚠️ Store global_step in ARCEnvironmentManager
9. ✅ Integration in RayPPOTrainer.fit()

### Implementation Complexity Assessment

**Low Complexity** (straightforward):
- ActionRecord/SyncRecord dataclasses
- EnvironmentSynchronizer data structures
- Single-env methods in ARCMultiProcessEnv
- Score getters in ARCEnv
- Memory clear_single_env()

**Medium Complexity** (requires careful design):
- evaluate_sync_policy() logic
- Sync mapping creation
- Retry logic

**High Complexity** (integration challenges):
- step_single_env() wrapper with memory recording
- Selective reset logic
- Coordinating sync between trainer and env_manager
- Global step propagation

## Final Verdict

### Design Quality: ✅ SOUND
- All components are well-defined
- Data flows are clear
- Integration points are identified

### Implementation Feasibility: ✅ FEASIBLE
- No fundamental blockers
- All required data is available
- API extensions are straightforward

### Critical Items to Address:
1. **step_single_env() wrapper in ARCEnvironmentManager** - Essential for memory recording
2. **Track previous_info_list** - Needed for score_before
3. **Global step propagation** - Needed for action records
4. **Selective reset logic** - Some envs reset (sync), others persist

### Estimated Implementation Effort:
- **Core Synchronizer**: 200-300 lines
- **API Extensions**: 100 lines
- **Integration**: 100-150 lines
- **Testing**: Significant
- **Total**: ~500-600 lines + tests

## Recommendations

1. **Start with Phase 1**: Implement EnvironmentSynchronizer in isolation with unit tests
2. **Then Phase 2**: Add single-env API methods
3. **Then Phase 3**: Implement action replay with strict verification
4. **Test incrementally**: Don't integrate until each phase is validated
5. **Add logging liberally**: This is complex - good logging is essential for debugging

The design is solid and ready for implementation!

