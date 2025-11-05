# Environment Synchronization Design Document

## Executive Summary

**Goal**: Enable parallel environments to synchronize underperforming environments to high-performing ones by replaying action sequences, improving training efficiency by focusing computational resources on promising trajectories.

**Context**: Built on top of `enable_persistence=True`, which keeps environments alive across training steps without resetting.

**Core Mechanism**: 
1. Track action sequences and scores for each environment
2. At end of each training step, identify underperformers (score gap > threshold)
3. Before next training step, synchronize underperformers to high-performers by replaying actions

**Key Benefit**: Prevents wasted computation on low-performing environments while maintaining exploration diversity through action replay.

---

## Finalized Design Decisions

Based on requirements clarification:

1. **Verification Strictness**: No tolerance - require EXACT match of both score AND game state after replay
2. **Memory Handling**: Memory automatically records during replay (via `ARCEnvironmentManager.step()` calling `_store_memory_based_on_mode()`)
3. **Max Syncs Per Step**: No limit - sync all underperformers identified by policy
4. **Threshold Type**: Fixed `sync_score_gap` value (not adaptive)

---

## Overview

### Current Flow with Persistence
```
Training Step 1:
- Reset envs (open scorecards + RESET)
- Run rollouts (collect 160 samples from 8 envs × 20 steps)
- Train policy
- Envs end with scores: [3, 1, 5, 2, 4, 1, 3, 2]

Training Step 2:
- Skip reset (envs continue from current state)
- Run rollouts from current states
- Envs with score 1 continue from score 1 (inefficient exploration)
```

### Proposed Flow with Synchronization
```
Training Step 1:
- Reset envs (open scorecards + RESET)
- Run rollouts, track action sequences
- Train policy
- Envs end with scores: [3, 1, 5, 2, 4, 1, 3, 2]
- Record: env_2 has highest score (5), action_seq = [a1, a2, a3, ...]

Training Step 2:
- Synchronization phase:
  - Max score = 5, threshold = 2
  - Underperformers: envs with score < 3 → [env_1(1), env_5(2), env_7(2)]
  - Sync env_1 to env_2 (replay env_2's actions)
  - Sync env_5 to env_2 (replay env_2's actions)
  - Sync env_7 to env_4 (replay env_4's actions, score 4)
- Skip reset for non-synced envs
- Run rollouts from synchronized states
- Now all envs start from score ≥ 3 (more efficient exploration)
```

---

## Design Components

### 1. Action Sequence Tracker

**Purpose**: Record complete action history for each environment to enable state replay.

**Data Structure**:
```python
class EnvironmentSynchronizer:
    def __init__(self):
        self._action_sequences = {}  # {env_id: List[ActionRecord]}
        self._current_scores = {}    # {env_id: int}
        self._environment_states = {} # {env_id: StateInfo}
    
    @dataclass
    class ActionRecord:
        text_action: str           # "<answer>(10, 20)</answer>"
        action_id: int             # 6 (for ACTION6)
        action_data: Dict          # {'x': 10, 'y': 20}
        score_before: int          # Score before action
        score_after: int           # Score after action
        state_after: str           # Game state after action ("PLAYING", "WIN", "GAME_OVER")
        step_idx: int              # Step number in sequence
        training_step: int         # Which training iteration
```

**Location**: `agent_system/environments/synchronizer.py` (new file)

### 2. State Information

**Purpose**: Track comprehensive state for each environment.

```python
@dataclass
class EnvironmentState:
    env_id: int
    current_score: int
    action_sequence: List[ActionRecord]
    card_id: str              # API session ID
    game_id: str
    current_guid: str         # Current frame GUID
    state: str                # "PLAYING", "WIN", "GAME_OVER"
    total_steps: int          # Total steps taken (across all training iterations)
    training_step_created: int # Which training step this env was last synced/reset
```

### 3. Synchronization API

**Core Function**:
```python
def synchronize_environment(
    self,
    target_env_id: int,
    source_env_id: int,
    envs: ARCMultiProcessEnv
) -> bool:
    """
    Synchronize target environment to match source environment's state.
    
    Process:
    1. Get source environment's action sequence
    2. Reset target environment (open new scorecard + RESET)
    3. Replay source's action sequence step-by-step
    4. Verify final score matches (or is close)
    
    Args:
        target_env_id: Environment to update
        source_env_id: Environment to copy from
        envs: Environment manager for executing actions
        
    Returns:
        bool: True if sync successful, False if failed
        
    Raises:
        SynchronizationError: If replay fails or scores don't match
    """
```

**Helper Functions**:
```python
def replay_action_sequence(
    self,
    env_id: int,
    action_sequence: List[ActionRecord],
    envs: ARCMultiProcessEnv
) -> int:
    """
    Replay a sequence of actions on a specific environment.
    
    Returns:
        Final score after replay
    """

def verify_sync_success(
    self,
    target_env_id: int,
    expected_score: int,
    expected_state: str
) -> Tuple[bool, str]:
    """
    Verify that synchronization reached the expected score AND state.
    
    Args:
        target_env_id: Environment that was synced
        expected_score: Expected final score (must match exactly)
        expected_state: Expected game state (must match exactly)
        
    Returns:
        (success: bool, message: str)
    """
```

### 4. Synchronization Policy

**Policy Evaluator**:
```python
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
        
    Example:
        {1: 2, 5: 2, 7: 4}  # Sync env_1 to env_2, env_5 to env_2, env_7 to env_4
    """
    # Get current scores
    scores = {env_id: self._current_scores[env_id] for env_id in self._current_scores}
    
    # Find highest score(s)
    max_score = max(scores.values())
    high_performers = [env_id for env_id, score in scores.items() if score == max_score]
    
    # Identify underperformers
    underperformers = [
        env_id for env_id, score in scores.items() 
        if (max_score - score) >= sync_score_gap
    ]
    
    # Create sync mapping based on strategy
    sync_mapping = {}
    if sync_strategy == 'random':
        for target_id in underperformers:
            source_id = random.choice(high_performers)
            sync_mapping[target_id] = source_id
    elif sync_strategy == 'best_only':
        # All sync to the single best (or first best if ties)
        best_id = high_performers[0]
        for target_id in underperformers:
            sync_mapping[target_id] = best_id
    elif sync_strategy == 'round_robin':
        for i, target_id in enumerate(underperformers):
            source_id = high_performers[i % len(high_performers)]
            sync_mapping[target_id] = source_id
    
    return sync_mapping
```

---

## Configuration Parameters

### New Config Section
```yaml
env:
  enable_persistence: true  # Required for synchronization
  
  # Synchronization parameters
  enable_sync: false  # Default: disabled for backward compatibility
  sync_score_gap: 2   # Sync if score < (max_score - 2)
  sync_strategy: 'random'  # 'random', 'best_only', 'round_robin'
  sync_frequency: 1   # How often to evaluate (every N training steps)
  sync_verify: true   # Verify sync reached expected score AND state (exact match required)
  sync_max_retries: 3 # Max attempts if sync fails
  sync_keep_history_steps: 10  # Keep action sequences from last N training steps
```

### Parameter Definitions

**`enable_sync`** (bool, default: False):
- Master switch for synchronization feature
- Requires `enable_persistence=True`
- When disabled, no synchronization occurs

**`sync_score_gap`** (int, default: 2):
- Minimum score difference to trigger synchronization
- If `max_score - env_score >= sync_score_gap`, env is marked for sync
- Higher values = more selective (fewer syncs)
- 0 = sync all non-maximum environments

**`sync_strategy`** (str, default: 'random'):
- **'random'**: Each underperformer syncs to a randomly chosen high-performer
- **'best_only'**: All underperformers sync to single highest-scoring environment
- **'round_robin'**: Distribute underperformers evenly across high-performers

**`sync_frequency`** (int, default: 1):
- Evaluate and sync every N training steps
- 1 = every step (aggressive)
- 5 = every 5 steps (conservative)

**`sync_verify`** (bool, default: True):
- After replay, verify both score AND game state match expected values
- No tolerance - must be exact match
- If mismatch, retry

**`sync_max_retries`** (int, default: 3):
- If sync fails (score or state mismatch), retry up to N times
- After max retries, keep environment as-is (don't crash training)

---

## Integration Points

### Point 1: Action Recording (During Rollout)

**Location**: `ARCEnvironmentManager.step()` or `ARCEnv.step()`

**When**: After each environment step executes successfully

**What to Record**:
```python
# In ARCEnv.step() after line 402 (after reward calculation):
action_record = ActionRecord(
    text_action=original_text_action,  # From projection
    action_id=action,
    action_data=action_data,
    score_before=prev_score,
    score_after=frame.score,
    step_idx=self._step_counter,
    training_step=global_step
)
self.synchronizer.record_action(env_id, action_record)
```

### Point 2: Score Tracking (End of Rollout)

**Location**: `TrajectoryCollector.vanilla_multi_turn_loop()` after line 868

**When**: After rollout completes and success evaluation, before wandb logging

**What to Update**:
```python
# After success evaluation (line 868-875):
success: Dict[str, np.ndarray] = envs.success_evaluator(...)

# Add score tracking for synchronizer
if hasattr(self, 'synchronizer') and self.synchronizer is not None:
    for env_idx in range(batch_size):
        if len(total_infos[env_idx]) > 0:
            final_info = total_infos[env_idx][-1]
            self.synchronizer.update_score(
                env_id=env_idx,
                score=final_info['score'],
                state=final_info['state']
            )
```

### Point 3: Synchronization Evaluation (Between Training Steps)

**Location**: `RayPPOTrainer.fit()` in `verl/trainer/ppo/ray_trainer.py`

**When**: After PPO update, before next rollout

**Pseudocode**:
```python
# In RayPPOTrainer.fit() after training update:
if self.config.env.get('enable_sync', False):
    if self.global_steps % self.config.env.sync_frequency == 0:
        # Evaluate sync policy
        sync_mapping = self.synchronizer.evaluate_sync_policy(
            sync_score_gap=self.config.env.sync_score_gap,
            sync_strategy=self.config.env.sync_strategy
        )
        
        # Execute synchronization
        if len(sync_mapping) > 0:
            logger.info(f"Synchronizing {len(sync_mapping)} environments at step {self.global_steps}")
            self.synchronizer.execute_sync(sync_mapping, self.envs)
```

### Point 4: Synchronization Execution (Before Next Rollout)

**Location**: New method in `EnvironmentSynchronizer`

**When**: Called from trainer between training steps

**Process**:
1. For each (target_id, source_id) in sync_mapping:
   - Reset target environment (API: open scorecard + RESET)
   - Get source environment's action sequence
   - Replay actions one-by-one on target
   - Verify final score matches (within tolerance)
   - Update tracker with new state

---

## Data Flow

### Across Training Steps

```
Training Step 1:
├─ Reset all envs (normal reset)
├─ Run rollouts
│  ├─ For each step:
│  │  ├─ Execute action
│  │  └─ Record: synchronizer.record_action(env_id, action_record)
│  └─ End: synchronizer.update_score(env_id, final_score)
├─ Evaluate policy: scores = [3, 1, 5, 2, 4, 1, 3, 2]
├─ Determine sync: max=5, gap=2 → sync envs [1, 5] (scores 1,1 < 3)
└─ Train PPO

Training Step 2:
├─ Execute synchronization:
│  ├─ Sync env_1 → env_2 (target randomly chosen from high scorers)
│  │  ├─ Reset env_1 (new scorecard + RESET)
│  │  ├─ Replay env_2's action sequence on env_1
│  │  └─ Verify: env_1 now at score 5
│  └─ Sync env_5 → env_4
│     ├─ Reset env_5
│     ├─ Replay env_4's action sequence
│     └─ Verify: env_5 now at score 4
├─ Skip reset for non-synced envs (persistence)
├─ Run rollouts from new states: [3, 5, 5, 2, 4, 4, 3, 2]
└─ Train PPO
```

---

## Detailed Design

### Component 1: EnvironmentSynchronizer Class

**File**: `agent_system/environments/synchronizer.py` (new)

**Responsibilities**:
1. Track action sequences per environment
2. Track current scores per environment
3. Evaluate which environments need synchronization
4. Execute synchronization by replaying actions
5. Maintain synchronization statistics for logging

**Key Methods**:

```python
class EnvironmentSynchronizer:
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
        self._sync_history = []  # List[SyncRecord]
        
        # Statistics
        self._total_syncs_performed = 0
        self._sync_failures = 0
    
    def record_action(
        self,
        env_id: int,
        text_action: str,
        action_id: int,
        action_data: Dict,
        score_before: int,
        score_after: int,
        state_after: str,
        training_step: int
    ):
        """Record an action executed by an environment."""
        pass
    
    def update_score(self, env_id: int, score: int, state: str):
        """Update current score and state for an environment."""
        pass
    
    def get_action_sequence(self, env_id: int) -> List[ActionRecord]:
        """Get full action sequence for an environment."""
        pass
    
    def evaluate_sync_policy(
        self,
        sync_score_gap: int,
        sync_strategy: str
    ) -> Dict[int, int]:
        """Determine which envs to sync and to which targets."""
        pass
    
    def execute_sync(
        self,
        sync_mapping: Dict[int, int],
        envs: ARCMultiProcessEnv
    ) -> Dict[str, Any]:
        """
        Execute synchronization for all mapped environments.
        
        Returns:
            Statistics dict with success/failure counts
        """
        pass
    
    def clear_sequences_before_step(self, training_step: int):
        """
        Clear action sequences recorded before a certain training step.
        Prevents unbounded memory growth.
        """
        pass
```

### Component 2: Action Replay Mechanism

**Challenge**: Need to replay actions on a fresh environment to reach target state.

**Approach**:
```python
def _replay_actions_on_env(
    self,
    env_id: int,
    action_sequence: List[ActionRecord],
    envs: ARCMultiProcessEnv
) -> Tuple[bool, int]:
    """
    Replay a sequence of actions on a specific environment.
    
    Process:
    1. Ensure env is at initial state (just reset)
    2. For each action in sequence:
       - Execute action via envs.step() (single env)
       - Check score matches expected
       - If mismatch, log warning but continue
    3. Return final score
    
    Args:
        env_id: Which environment to replay on
        action_sequence: List of actions to replay
        envs: Multi-process environment manager
        
    Returns:
        (success: bool, final_score: int)
    """
    final_score = 0
    
    for action_record in action_sequence:
        # Execute action on specific environment
        actions = [None] * self.num_envs
        action_data_list = [None] * self.num_envs
        
        actions[env_id] = action_record.action_id
        action_data_list[env_id] = action_record.action_data
        
        # Step only the target environment
        obs_list, reward_list, done_list, info_list = envs.step(actions, action_data_list)
        
        final_score = info_list[env_id]['score']
        
        # Optional: verify intermediate scores
        if action_record.score_after != final_score:
            logger.warning(
                f"Replay score mismatch at step {action_record.step_idx}: "
                f"expected {action_record.score_after}, got {final_score}"
            )
    
    return True, final_score
```

**Issue**: Current ARCMultiProcessEnv.step() operates on ALL environments, not individual ones.

**Solution Options**:

**Option A**: Add single-env methods to ARCMultiProcessEnv (Recommended):
```python
def step_single_env(self, env_id: int, action: int, action_data: Dict):
    """Execute action on a single environment."""
    future = self.workers[env_id].step.remote(action, action_data)
    result = ray.get(future)
    return result  # (obs, reward, done, info)
```
**Pros**: Clean, efficient, doesn't affect other envs
**Cons**: Need wrapper at ARCEnvironmentManager level for memory recording

**Option B**: Use full step() with no-op actions for other envs:
```python
def replay_on_env(env_id, action_record):
    # Create actions for all envs
    actions = [0] * num_envs  # 0 = RESET action
    action_data_list = [None] * num_envs
    
    # Only target env gets real action
    actions[env_id] = action_record.action_id
    action_data_list[env_id] = action_record.action_data
    
    # All envs step (but only target has meaningful action)
    env_manager.step([text_actions])  # Goes through ARCEnvironmentManager
    # Memory automatically records for ALL envs (including replayed action)
```
**Pros**: Memory recording works automatically
**Cons**: Wasteful (all envs execute RESET action unnecessarily)

**CRITICAL**: Need wrapper in ARCEnvironmentManager:
```python
def step_single_env_with_memory(self, env_id, text_action, action_id, action_data):
    """Step single env and record to memory."""
    # Call low-level step
    obs, reward, done, info = self.envs.step_single_env(env_id, action_id, action_data)
    
    # Manually record to memory (since we bypassed normal step())
    # This requires refactoring _store_memory_based_on_mode to handle single env
```

**Recommendation**: Option A with memory wrapper (cleaner separation of concerns)

**CRITICAL IMPLEMENTATION NOTE**:
The design document originally stated "memory records automatically during replay", but this is only true if we call through `ARCEnvironmentManager.step()`. Since single-env operations bypass the environment manager, we MUST add a wrapper method:

```python
# In ARCEnvironmentManager
def step_single_env_with_memory(
    self,
    env_id: int,
    text_action: str
) -> Tuple[Any, float, bool, Dict]:
    """
    Execute action on single environment and record to memory.
    
    This is the CORRECT way to replay actions during synchronization.
    It ensures memory recording happens just like normal step().
    """
    # 1. Project action
    actions, valids, action_data_list = self.projection_f([text_action])
    
    # 2. Execute on single env (low-level call)
    obs, reward, done, info = self.envs.step_single_env(
        env_id, actions[0], action_data_list[0]
    )
    
    # 3. Record to memory (same as normal step())
    # Build single-env versions of pre_obs and current_obs for this env
    pre_obs_single = [self.pre_obs[env_id]]
    current_obs_single = [self.current_obs[env_id]]
    next_obs_single = [obs]
    text_actions_single = [text_action]
    
    self._store_memory_based_on_mode(
        text_actions_single, pre_obs_single, current_obs_single, next_obs_single
    )
    
    # 4. Update pre_obs for next step
    if self.memory_store_mode == 'response':
        self.pre_obs[env_id] = self._build_text_only_obs([obs], [info])[0]
    elif self.memory_store_mode == 'component':
        self.pre_obs[env_id] = self._extract_component_contexts([obs])[0]
    
    # 5. Update current_obs
    self.current_obs[env_id] = obs
    
    return obs, reward, done, info
```

---

## Synchronization Workflow

### High-Level Flow

```python
def perform_synchronization_step(
    trainer: RayPPOTrainer,
    training_step: int
):
    """
    Perform synchronization between training steps.
    Called from RayPPOTrainer.fit() loop.
    """
    # 1. Check if sync is enabled and due
    if not trainer.config.env.enable_sync:
        return
    
    if training_step % trainer.config.env.sync_frequency != 0:
        return
    
    # 2. Evaluate sync policy
    sync_mapping = trainer.synchronizer.evaluate_sync_policy(
        sync_score_gap=trainer.config.env.sync_score_gap,
        sync_strategy=trainer.config.env.sync_strategy
    )
    
    if len(sync_mapping) == 0:
        logger.info(f"No synchronization needed at step {training_step}")
        return
    
    logger.info(
        f"Synchronizing {len(sync_mapping)} environments at step {training_step}. "
        f"Mapping: {sync_mapping}"
    )
    
    # 3. Execute synchronization
    sync_stats = trainer.synchronizer.execute_sync(sync_mapping, trainer.envs)
    
    # 4. Log statistics
    logger.info(
        f"Synchronization complete: "
        f"{sync_stats['success']} succeeded, {sync_stats['failed']} failed"
    )
    
    # 5. Update wandb metrics
    if wandb.run is not None:
        wandb.log({
            'sync/num_synced': len(sync_mapping),
            'sync/success_rate': sync_stats['success'] / len(sync_mapping),
            'sync/avg_score_before': sync_stats['avg_score_before'],
            'sync/avg_score_after': sync_stats['avg_score_after']
        }, step=training_step)
```

### Detailed Synchronization Process

```
For each (target_env_id, source_env_id) in sync_mapping:
    
    1. Get source environment state:
       - action_sequence = synchronizer.get_action_sequence(source_env_id)
       - expected_score = synchronizer.get_score(source_env_id)
    
    2. Reset target environment:
       - envs.reset_single_env(target_env_id)
       - Opens new scorecard for target
       - Sends RESET to initialize game
    
    3. Replay action sequence:
       For each action in action_sequence:
           - envs.step_single_env(target_env_id, action.action_id, action.action_data)
           - Track intermediate scores
    
    4. Verify synchronization:
       - final_score = envs.get_score(target_env_id)
       - if final_score != expected_score:
           - Log warning
           - Optionally retry or accept
    
    5. Update tracker:
       - synchronizer.update_after_sync(target_env_id, source_env_id, final_score)
       - Mark that target now has source's action sequence
       - Update sync history for logging
```

---

## Data Structures

### ActionRecord
```python
@dataclass
class ActionRecord:
    """Single action executed by an environment."""
    text_action: str           # Raw text: "<answer>(10, 20)</answer>"
    action_id: int             # Projected action: 6
    action_data: Dict          # Projected data: {'x': 10, 'y': 20}
    score_before: int          # Score before this action
    score_after: int           # Score after this action
    state_after: str           # Game state after action ("PLAYING", "WIN", "GAME_OVER")
    step_idx: int              # Step number within this rollout
    training_step: int         # Global training step when action was taken
    timestamp: float           # When action was recorded
```

### SyncRecord
```python
@dataclass
class SyncRecord:
    """Record of a synchronization event."""
    training_step: int         # When sync occurred
    target_env_id: int         # Environment that was synced
    source_env_id: int         # Environment used as template
    score_before: int          # Target's score before sync
    score_after: int           # Target's score after sync
    expected_score: int        # Source's score (expected final)
    success: bool              # Whether sync succeeded
    replay_steps: int          # Number of actions replayed
    timestamp: float
```

### EnvironmentState
```python
@dataclass
class EnvironmentState:
    """Current state of an environment."""
    env_id: int
    current_score: int
    total_steps: int           # Total actions taken (across all training steps)
    action_sequence: List[ActionRecord]
    last_sync_step: int        # Training step when last synced (-1 if never)
    sync_count: int            # How many times this env was synced
    is_terminal: bool          # Whether in WIN/GAME_OVER state
```

---

## Edge Cases and Solutions

### Edge Case 1: All Environments Have Same Score

**Scenario**: All 8 environments at score 3

**Behavior**: 
- No synchronization needed
- All environments continue from current state
- Log: "No score gap detected, skipping sync"

### Edge Case 2: Replay Fails (Score Mismatch)

**Scenario**: Replay env_2's actions on env_1, but final score is 4 instead of 5

**Possible Causes**:
- API non-determinism
- Action sequence incomplete
- Different game state

**Solutions**:
1. **Retry**: Attempt replay again (up to `sync_max_retries`)
2. **Strict Verification**: Require exact match of both score AND state (no tolerance)
3. **Fallback**: If all retries fail, keep environment as-is and log error
4. **Logging**: Record failure for analysis and debugging

### Edge Case 3: Source Environment in Terminal State

**Scenario**: Highest-scoring env (score 10) is in WIN state

**Behavior**:
- Still use it as sync source (replay its winning action sequence)
- Target will also reach WIN state after replay
- In next rollout, both will be in terminal state (acceptable)

### Edge Case 4: Multiple High Performers (Tie)

**Scenario**: 3 envs at score 5 (tied for highest)

**Behavior**:
- All 3 are eligible as sync sources
- Underperformers randomly distributed among the 3
- Maintains diversity even when syncing

### Edge Case 5: Synchronization During Validation

**Behavior**: Validation environments should NEVER be synchronized
- Validation should always reset to initial state for consistency
- Synchronizer only operates on training environments
- Config: `enable_sync` only applies to `self.envs`, not `self.val_envs`

---

## Implementation Considerations

### Memory Management

**Problem**: Action sequences grow unboundedly across training steps

**Solutions**:

**Option A**: Keep only recent sequences
```python
def clear_old_sequences(self, keep_steps: int = 5):
    """Keep only actions from last N training steps."""
    current_step = self._current_training_step
    cutoff_step = current_step - keep_steps
    
    for env_id in self._action_sequences:
        self._action_sequences[env_id] = [
            action for action in self._action_sequences[env_id]
            if action.training_step > cutoff_step
        ]
```

**Option B**: Compress sequences
```python
# Keep full sequence only for high performers
# For others, keep only recent N actions
```

**Recommendation**: Option A with `keep_steps=10`

### Concurrency and Ray

**Challenge**: ARCMultiProcessEnv uses Ray workers, need thread-safe synchronization

**Approach**:
```python
def execute_sync(self, sync_mapping, envs):
    """
    Execute synchronization for multiple environments.
    
    Options:
    1. Sequential: Sync one env at a time (simpler, slower)
    2. Parallel: Sync multiple envs simultaneously (complex, faster)
    """
    
    # Option 1: Sequential (recommended for initial implementation)
    results = []
    for target_id, source_id in sync_mapping.items():
        result = self._sync_single_env(target_id, source_id, envs)
        results.append(result)
    
    # Option 2: Parallel (future optimization)
    # futures = []
    # for target_id, source_id in sync_mapping.items():
    #     future = self._sync_single_env_async(target_id, source_id, envs)
    #     futures.append(future)
    # results = ray.get(futures)
```

### Integration with Persistence

**Key Insight**: Synchronization is an **extension** of persistence, not a replacement.

**Combined Behavior**:
- Environments that are NOT synced: Skip reset (persistence)
- Environments that ARE synced: Full reset + replay (synchronization)
- Memory: Clear before replay, then automatically populated during replay

**Memory Recording During Replay**:
- When `step_single_env()` is called during replay, it goes through `ARCEnvironmentManager.step()`
- `step()` automatically calls `_store_memory_based_on_mode()` for each action
- This means replayed actions are automatically recorded in memory
- No special handling needed - memory system works transparently

**Modified Reset Logic**:
```python
def reset(self, kwargs):
    # Determine which envs need reset
    envs_to_sync = self._get_envs_to_sync()  # From synchronizer
    
    for env_id in range(num_envs):
        if env_id in envs_to_sync:
            # Full reset for sync
            skip_reset = False
        else:
            # Persistence mode
            skip_reset = self.persistence_enabled and self.first_reset_done
        
        # Call reset with per-env skip flag
        obs, info = self.envs.reset_single(env_id, skip_reset=skip_reset)
```

---

## API Extensions Needed

### 1. Single-Environment Operations in ARCMultiProcessEnv

**New Methods**:
```python
def reset_single_env(self, env_id: int) -> Tuple[Any, Dict]:
    """Reset a specific environment, return obs and info."""
    future = self.workers[env_id].reset.remote(seed=0, skip_reset=False)
    obs, info = ray.get(future)
    return obs, info

def step_single_env(
    self,
    env_id: int,
    action: int,
    action_data: Dict
) -> Tuple[Any, float, bool, Dict]:
    """Execute action on a specific environment."""
    future = self.workers[env_id].step.remote(action, action_data)
    obs, reward, done, info = ray.get(future)
    return obs, reward, done, info

def get_score_single_env(self, env_id: int) -> int:
    """Get current score of a specific environment."""
    future = self.workers[env_id].render.remote('state')
    state = ray.get(future)
    # Extract score from state or call a new method
    # May need to add get_score() method to ARCWorker/ARCEnv
```

### 2. Score Getter in ARCEnv

```python
def get_current_score(self) -> int:
    """Get current score without modifying state."""
    if self.current_frame is None:
        return 0
    frame = ARCFrameData.from_dict(self.current_frame)
    return frame.score

def get_current_state(self) -> str:
    """Get current game state without modifying state."""
    if self.current_frame is None:
        return "NOT_PLAYED"
    frame = ARCFrameData.from_dict(self.current_frame)
    return frame.state
```

### 3. Memory Clear for Single Environment (memory.py)

```python
# In SimpleMemory class
def clear_single_env(self, env_id: int):
    """Clear memory for a specific environment."""
    if self._data is None or env_id >= len(self._data):
        raise ValueError(f"Invalid env_id: {env_id}")
    self._data[env_id] = []
```

### 4. Modified Reset to Support Per-Env Control

**Current**: `ARCMultiProcessEnv.reset()` resets ALL environments

**Needed**: Selective reset
```python
def reset(self, skip_reset=False, env_ids_to_reset=None):
    """
    Reset environments selectively.
    
    Args:
        skip_reset: Default skip behavior for all envs
        env_ids_to_reset: List of env IDs to force reset (overrides skip_reset)
    """
    futures = []
    for i, worker in enumerate(self.workers):
        if env_ids_to_reset is not None:
            should_skip = skip_reset and (i not in env_ids_to_reset)
        else:
            should_skip = skip_reset
        
        future = worker.reset.remote(seeds[i], skip_reset=should_skip)
        futures.append(future)
    ...
```

---

## Synchronization Strategies

### Strategy 1: Random Assignment (Default)
```python
# Each underperformer randomly chooses a high-performer
underperformers = [env_1, env_5, env_7]
high_performers = [env_2, env_4, env_6]

sync_mapping = {
    env_1: random.choice([env_2, env_4, env_6]),  # → env_2
    env_5: random.choice([env_2, env_4, env_6]),  # → env_4
    env_7: random.choice([env_2, env_4, env_6]),  # → env_2
}
```
**Pros**: Maintains diversity, simple
**Cons**: May overload single high-performer

### Strategy 2: Best Only
```python
# All underperformers sync to single best
best_env = env_2  # Highest score
sync_mapping = {
    env_1: env_2,
    env_5: env_2,
    env_7: env_2
}
```
**Pros**: Guaranteed to sync to optimal
**Cons**: Reduces diversity, all underperformers become identical

### Strategy 3: Round Robin
```python
# Evenly distribute underperformers across high-performers
high_performers = [env_2, env_4, env_6]  # Sorted by score
underperformers = [env_1, env_5, env_7]

sync_mapping = {
    underperformers[0]: high_performers[0 % 3],  # env_1 → env_2
    underperformers[1]: high_performers[1 % 3],  # env_5 → env_4
    underperformers[2]: high_performers[2 % 3],  # env_7 → env_6
}
```
**Pros**: Balanced load, maintains diversity
**Cons**: Slightly more complex

---

## Integration Points Summary

### Initialization (main_ppo.py)
```python
# In TaskRunner.run()
if config.env.get('enable_sync', False):
    from agent_system.environments.synchronizer import EnvironmentSynchronizer
    synchronizer = EnvironmentSynchronizer(
        num_envs=config.data.train_batch_size * config.env.rollout.n,
        config=config
    )
    trainer.synchronizer = synchronizer
```

### Action Recording (arc_env_manager.py)
```python
# In ARCEnvironmentManager.step() after line 121
def step(self, text_actions):
    actions, valids, action_data_list = self.projection_f(text_actions)
    
    # Store scores before step for sync tracking
    scores_before = [info['score'] for info in self.current_states_info]  # Need to track this
    
    next_obs_list, reward_list, done_list, info_list = self.envs.step(actions, action_data_list)
    
    # Record actions if synchronizer exists
    if hasattr(self, 'synchronizer') and self.synchronizer is not None:
        for i in range(len(text_actions)):
            self.synchronizer.record_action(
                env_id=i,
                text_action=text_actions[i],
                action_id=actions[i],
                action_data=action_data_list[i],
                score_before=scores_before[i],
                score_after=info_list[i]['score'],
                state_after=info_list[i]['state'],
                training_step=self.current_training_step  # Need to pass this from trainer
            )
```

### Synchronization Execution (ray_trainer.py)
```python
# In RayPPOTrainer.fit(), after PPO update
with _timer("sync", timing_raw):
    if self.config.env.get('enable_sync', False):
        if self.global_steps % self.config.env.sync_frequency == 0:
            sync_stats = self.perform_synchronization()
            metrics.update(sync_stats)
```

---

## Metrics and Logging

### Wandb Metrics

**Per Training Step**:
- `sync/num_synced`: Number of environments synchronized
- `sync/num_underperformers`: Environments below threshold
- `sync/num_high_performers`: Environments at max score
- `sync/max_score`: Highest score across all environments
- `sync/min_score`: Lowest score across all environments
- `sync/score_gap`: max_score - min_score
- `sync/avg_score_before_sync`: Average score of synced envs before
- `sync/avg_score_after_sync`: Average score of synced envs after
- `sync/success_rate`: Percentage of successful synchronizations

**Cumulative**:
- `sync/total_syncs_performed`: Total syncs across all training
- `sync/total_failures`: Total sync failures

### Logging Examples

```
[Step 5] Synchronization evaluation:
  Max score: 5 (envs: [2, 4])
  Underperformers (score < 3): [env_1(1), env_5(2), env_7(2)]
  Sync mapping: {1: 2, 5: 4, 7: 2}

[Step 5] Synchronizing env_1 to env_2:
  Source: env_2 (score 5, 12 actions)
  Target: env_1 (score 1)
  Replaying 12 actions...
  Final score: 5 ✓ (match)
  
[Step 5] Synchronization complete:
  Synced: 3 environments
  Success: 3/3 (100%)
  Avg score improvement: 1.0 → 4.7
```

---

## Open Questions and Design Decisions

### Question 1: When to Clear Action Sequences?

**Options**:
- **A**: Keep all actions forever (unbounded growth)
- **B**: Keep only last N training steps (bounded)
- **C**: Clear after synchronization (minimal memory)

**Recommendation**: Option B with N=10 training steps

**Rationale**: Need history for sync, but don't need very old actions

### Question 2: How to Handle Replay Failures?

**DECISION**: No tolerance - require exact match of both score AND game state (frame)

**Verification**:
- After replay, check `info['score'] == expected_score`
- Also verify `info['state']` matches expected state
- If mismatch, retry up to `sync_max_retries` times
- If all retries fail, log error and keep environment as-is (don't crash training)

**Implementation**:
```python
def verify_sync_success(target_env_id, expected_score, expected_state):
    actual_score = self._current_scores[target_env_id]
    actual_state = self._current_states[target_env_id]
    
    if actual_score != expected_score:
        return False, f"Score mismatch: {actual_score} != {expected_score}"
    if actual_state != expected_state:
        return False, f"State mismatch: {actual_state} != {expected_state}"
    return True, "Success"
```

### Question 3: Should Synced Environments Share Memory?

**DECISION**: Memory will automatically record during replay

**Behavior**:
- When replaying actions on target environment, `ARCEnvironmentManager.step()` is called
- `step()` automatically calls `self._store_memory_based_on_mode()` (line 128 in arc_env_manager.py)
- This stores (observation, action, validity) for each replayed step
- Result: Target environment's memory will contain the replay history

**Implication**:
- Need to clear target's memory BEFORE replay begins
- After sync, target has fresh memory built from replay
- Memory will match source's action sequence but with target's observations

**Implementation Note**:
```python
def synchronize_environment(target_env_id, source_env_id, envs):
    # 1. Reset target environment
    envs.reset_single_env(target_env_id)
    
    # 2. Clear target's memory (via env manager)
    env_manager.memory.clear_single_env(target_env_id)
    
    # 3. Replay actions (memory records automatically during step())
    for action in source_action_sequence:
        envs.step_single_env(target_env_id, action.action_id, action.action_data)
        # ARCEnvironmentManager.step() automatically records to memory
    
    # 4. Target now has fresh memory from replay
```

### Question 4: Frequency of Synchronization

**Options**:
- **A**: Every training step (`sync_frequency=1`)
- **B**: Every N steps (`sync_frequency=5`)
- **C**: Adaptive based on score variance

**Recommendation**: Make it configurable, default to `sync_frequency=1`

**Rationale**: User can experiment with different frequencies

### Question 5: Should Validation Envs Be Synced?

**Answer**: NO

**Rationale**:
- Validation should be consistent across training
- Always reset to initial state for fair comparison
- Synchronization only on training envs

### Question 6: Interaction with Terminal States

**Scenario**: Env in WIN state (score 10), another env syncs to it

**Behavior**:
- Replay actions → target also reaches WIN state
- Next rollout: target stays in WIN (no special handling per Decision 1)
- This is acceptable (both envs achieved goal)

### Question 7: Action Sequence Truncation

**Problem**: With persistence, action sequences can become very long (hundreds of actions across many training steps)

**Options**:
- **A**: Always replay full sequence (slow but accurate)
- **B**: Replay only recent actions (fast but may not reach exact state)
- **C**: Use checkpointing (save intermediate states)

**Recommendation**: Option A for initial implementation, Option C for optimization

---

## Performance Considerations

### Synchronization Overhead

**Time per Sync**:
```
Reset target env: ~100ms (API call)
Replay N actions: N × 100ms (each action is API call)
Verify score: ~50ms

Total for 20 actions: ~2.1 seconds
For 3 envs to sync: ~6.3 seconds
```

**Impact on Training**:
- Adds synchronization time between training steps
- Negligible compared to rollout time (160 samples × generation time)
- Worth it if prevents wasted computation on low-performers

### Memory Overhead

**Per Environment**:
```
Action sequence: 20 actions × 200 bytes = 4 KB
Score tracking: 8 bytes
State info: 100 bytes

Total per env: ~4.1 KB
For 16 envs: ~66 KB (negligible)
```

### API Call Load

**Without Sync**:
- Training step 1: 16 resets
- Training step 2+: 0 resets (persistence)

**With Sync** (assume 3 envs synced per step):
- Training step 1: 16 resets
- Training step 2: 3 resets + 60 steps (3 × 20 actions) = 63 API calls
- Training step 3: 2 resets + 40 steps = 42 API calls

**Net Effect**: More API calls than pure persistence, but still much better than full reset of all envs

---

## Backward Compatibility

### Default Configuration
```yaml
env:
  enable_persistence: true   # Persistence feature
  enable_sync: false         # Synchronization disabled by default
```

### Compatibility Matrix

| enable_persistence | enable_sync | Behavior |
|-------------------|-------------|----------|
| False | False | Original behavior (reset all envs each step) |
| True | False | Persistence only (envs continue, no sync) |
| True | True | Persistence + Synchronization |
| False | True | ERROR: Sync requires persistence |

**Validation**: If `enable_sync=True` but `enable_persistence=False`, raise error during initialization.

---

## Testing Strategy

### Unit Tests

1. **Action Recording**:
   - Test `record_action()` stores correctly
   - Test `get_action_sequence()` retrieves in order
   - Test memory limits work (clear old actions)

2. **Sync Policy Evaluation**:
   - Test `evaluate_sync_policy()` with various score distributions
   - Test all strategies (random, best_only, round_robin)
   - Test edge cases (all same score, all different scores)

3. **Action Replay**:
   - Test `replay_action_sequence()` reaches expected score
   - Test retry logic on failure
   - Test tolerance handling

### Integration Tests

1. **Full Sync Workflow**:
   ```
   Step 1: Record actions, envs at [3, 1, 5]
   Step 2: Sync env_1 to env_2, verify score becomes 5
   Step 3: Verify memory was cleared for env_1
   ```

2. **Persistence + Sync**:
   ```
   Step 1: Envs at [3, 1, 5]
   Step 2: Sync env_1→env_2, env_7 continues (persistence)
   Verify: env_1 at score 5 (synced), env_7 at score 3 (persisted)
   ```

3. **Terminal State Handling**:
   ```
   Step 1: env_2 reaches WIN (score 10)
   Step 2: Sync env_1 to env_2
   Verify: env_1 also at WIN after replay
   ```

### Validation Metrics

- Sync success rate (should be > 95%)
- Score distribution after sync (should be more concentrated)
- Training efficiency (samples from higher-scoring states)
- API call count (should be reasonable)

---

## Implementation Phases

### Phase 1: Core Synchronizer (No Integration)
- Implement `EnvironmentSynchronizer` class
- Action recording and retrieval
- Sync policy evaluation
- Unit tests

### Phase 2: API Extensions
- Add single-env operations to `ARCMultiProcessEnv`
- Add score getter to `ARCEnv`
- Test single-env reset and step

### Phase 3: Action Replay
- Implement action replay mechanism
- Test replay reaches expected scores
- Handle replay failures

### Phase 4: Integration
- Connect to `ARCEnvironmentManager`
- Connect to `RayPPOTrainer`
- Add configuration parameters

### Phase 5: Testing and Tuning
- Run full training with sync enabled
- Monitor metrics and adjust parameters
- Optimize performance

---

## File Structure

```
agent_system/environments/
├── synchronizer.py (NEW)
│   ├── ActionRecord (dataclass)
│   ├── SyncRecord (dataclass)
│   ├── EnvironmentState (dataclass)
│   └── EnvironmentSynchronizer (class)
│       ├── record_action()
│       ├── update_score()
│       ├── get_action_sequence()
│       ├── evaluate_sync_policy()
│       ├── execute_sync()
│       └── synchronize_single_env()
├── arc_env_manager.py (MODIFY)
│   ├── Add self.synchronizer in __init__()
│   ├── Modify step() to record actions to synchronizer
│   └── Modify reset() to handle selective reset for synced envs
└── env_package/arcagi/
    └── envs.py (MODIFY)
        ├── ARCEnv.get_current_score() (NEW)
        ├── ARCEnv.get_current_state() (NEW)
        ├── ARCMultiProcessEnv.reset_single_env() (NEW)
        └── ARCMultiProcessEnv.step_single_env() (NEW)

agent_system/memory/
└── memory.py (MODIFY)
    └── SimpleMemory.clear_single_env() (NEW)

agent_system/multi_turn_rollout/
└── rollout_loop.py (MODIFY)
    └── Add synchronizer.update_score() calls after rollout

verl/trainer/ppo/
└── ray_trainer.py (MODIFY)
    ├── Add self.synchronizer initialization
    └── Add synchronization execution between training steps

verl/trainer/config/
└── ppo_trainer.yaml (MODIFY)
    └── Add sync parameters under env section
```

---

## Configuration Schema

```yaml
env:
  # Persistence (prerequisite)
  enable_persistence: true
  
  # Synchronization
  enable_sync: false              # Master switch
  sync_score_gap: 2               # Trigger if score < (max - gap)
  sync_strategy: 'random'         # 'random', 'best_only', 'round_robin'
  sync_frequency: 1               # Evaluate every N training steps
  sync_verify: true               # Verify replay reached expected score AND state
  sync_max_retries: 3             # Retry attempts on failure (no tolerance, must match exactly)
  sync_keep_history_steps: 10     # Keep actions from last N training steps
```

---

## Example Usage

### Conservative Synchronization
```yaml
env:
  enable_sync: true
  sync_score_gap: 3       # Only sync if 3+ points behind
  sync_strategy: 'random'
  sync_frequency: 5       # Every 5 training steps
```
- Minimal disruption
- Only very underperforming envs are synced
- Infrequent evaluation

### Aggressive Synchronization (Your Extreme Example)
```yaml
env:
  enable_sync: true
  sync_score_gap: 1       # Sync if even 1 point behind
  sync_strategy: 'best_only'  # All sync to single best
  sync_frequency: 1       # Every training step
```
- Maximum convergence to best trajectory
- Reduces diversity
- Most compute-efficient

### Balanced Synchronization
```yaml
env:
  enable_sync: true
  sync_score_gap: 2
  sync_strategy: 'round_robin'
  sync_frequency: 2       # Every 2 steps
```
- Good balance of efficiency and diversity
- Recommended starting point

---

## Expected Benefits

### 1. Improved Sample Efficiency
- Fewer samples wasted on low-performing states
- More samples from promising regions of state space

### 2. Faster Convergence
- Concentrate exploration on successful trajectories
- Learn from best behaviors more quickly

### 3. Better Resource Utilization
- Don't waste GPU time on environments stuck at low scores
- API calls focused on productive exploration

### 4. Maintained Diversity
- With 'random' or 'round_robin' strategies
- Multiple high-performers provide different starting points

---

## Risks and Mitigation

### Risk 1: Loss of Diversity
**Problem**: All envs sync to same trajectory, lose exploration

**Mitigation**:
- Use 'random' or 'round_robin' strategies
- Don't sync if all envs within small range (e.g., max_gap < 2)
- Add noise/randomness in sync target selection

### Risk 2: Replay Non-Determinism
**Problem**: ARC-AGI API may not be deterministic, replay fails

**Mitigation**:
- Retry up to `sync_max_retries` times (no tolerance, require exact match)
- If all retries fail, keep environment as-is and log detailed error
- Don't crash training - gracefully handle failures
- Monitor failure rate to detect systematic API issues

### Risk 3: Synchronization Overhead
**Problem**: Too much time spent on sync, slows training

**Mitigation**:
- Use `sync_frequency > 1` (don't sync every step) to reduce overhead
- Use `sync_score_gap` to control how many envs are synced (higher gap = fewer syncs)
- Consider parallel execution for syncing multiple envs simultaneously (future optimization)

### Risk 4: Memory Leaks
**Problem**: Action sequences grow unboundedly

**Mitigation**:
- Keep only recent N training steps
- Clear sequences after sync completion
- Monitor memory usage

---

## Success Criteria

### Must Have:
1. Environments successfully sync to target scores (>90% success rate)
2. No crashes or errors during normal operation
3. Training continues to work with sync disabled (backward compatible)
4. Wandb metrics show synchronization events and success rates

### Should Have:
1. Sync overhead < 10% of total training time
2. Score distribution becomes more concentrated over training
3. Sample efficiency improves (measured by reward per sample)

### Nice to Have:
1. Parallel synchronization for multiple envs simultaneously
2. Checkpoint-based sync (save intermediate states for faster than full replay)
3. Sync history visualization in wandb (show which envs synced to which)

---

## Summary

This design enables **environment synchronization** as an extension of environment persistence. By tracking action sequences and selectively synchronizing underperforming environments to high-performers, we can improve training efficiency while maintaining exploration diversity.

**Next Steps** (after design approval):
1. Implement `EnvironmentSynchronizer` class
2. Add single-env API methods to `ARCMultiProcessEnv`
3. Integrate with `ARCEnvironmentManager` for action recording
4. Integrate with `RayPPOTrainer` for sync execution
5. Add configuration parameters
6. Test and validate

