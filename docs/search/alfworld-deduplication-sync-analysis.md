# ALFWorld Deduplication and Synchronization Analysis

This document analyzes how to implement observation-based deduplication/synchronization for ALFWorld environments, drawing from the existing ARC-AGI synchronization implementation.

---

## 1. Understanding Sync Mode in ARC-AGI

### 1.1 Core Components

The ARC-AGI synchronization system consists of:

1. **EnvironmentSynchronizer** (`agent_system/environments/synchronizer.py`)
   - Tracks action sequences per environment
   - Tracks current scores and states
   - Evaluates sync policy to determine which environments to sync
   - Executes synchronization by replaying actions

2. **Trigger Condition** (ARC-AGI specific)
   - Based on **score gap**: If `max_score - env_score >= sync_score_gap`, that env is an underperformer
   - Underperformers are synchronized to high performers

3. **Sync Execution**
   - Reset target environment to initial state
   - Replay source environment's action sequence
   - Verify final score and state match
   - Copy memory from source to target

### 1.2 Key Code in `evaluate_sync_policy` (lines 155-217 in synchronizer.py)

```python
def evaluate_sync_policy(self, sync_score_gap: int, sync_strategy: str = 'random') -> Dict[int, int]:
    scores = {env_id: self._current_scores[env_id] for env_id in range(self.num_envs)}
    max_score = max(scores.values())
    
    high_performers = [env_id for env_id, score in scores.items() if score == max_score]
    underperformers = [
        env_id for env_id, score in scores.items() 
        if (max_score - score) >= sync_score_gap
    ]
    
    # Create mapping: target -> source
    sync_mapping = {}
    for target_id in underperformers:
        source_id = random.choice(high_performers)  # or round_robin, best_only
        sync_mapping[target_id] = source_id
    
    return sync_mapping
```

### 1.3 Proposed Modification: Environment-Specific Sync Policies

To support different environments (ARC-AGI, ALFWorld, etc.) with different trigger conditions, we should add an `env_name` parameter to `evaluate_sync_policy` and branch accordingly.

**Proposed Code Change** in `synchronizer.py`:

```python
def evaluate_sync_policy(
    self,
    env_name: str,
    sync_score_gap: int = 2,
    sync_strategy: str = 'random',
    group_n: int = 1,
    current_observations: Dict[int, str] = None,  # For ALFWorld observation-based dedup
) -> Dict[int, int]:
    """
    Determine which environments should be synchronized.
    
    Args:
        env_name: Environment type ('arc', 'alfworld', etc.)
        sync_score_gap: Score gap threshold (for ARC-AGI)
        sync_strategy: 'random', 'best_only', 'round_robin'
        group_n: Number of envs per group (for ALFWorld within-group dedup)
        current_observations: Dict of env_id -> observation (for ALFWorld)
    
    Returns:
        Dict mapping {target_env_id: source_env_id}
    """
    if 'arc' in env_name.lower():
        # ARC-AGI: Score-based synchronization
        return self._evaluate_arc_sync_policy(sync_score_gap, sync_strategy)
    
    elif 'alfworld' in env_name.lower():
        # ALFWorld: Observation-based deduplication within groups
        return self._evaluate_alfworld_sync_policy(
            group_n=group_n,
            current_observations=current_observations,
            sync_strategy=sync_strategy
        )
    
    else:
        # Default: no sync
        logger.warning(f"No sync policy defined for env_name={env_name}")
        return {}

def _evaluate_arc_sync_policy(
    self,
    sync_score_gap: int,
    sync_strategy: str
) -> Dict[int, int]:
    """ARC-AGI: Sync underperformers to high performers based on score gap."""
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
        return {}
    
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
    
    return sync_mapping

def _evaluate_alfworld_sync_policy(
    self,
    group_n: int,
    current_observations: Dict[int, str],
    sync_strategy: str
) -> Dict[int, int]:
    """ALFWorld: Deduplicate environments with identical observations within groups."""
    if current_observations is None or len(current_observations) == 0:
        return {}
    
    sync_mapping = {}
    num_groups = self.num_envs // group_n
    
    for group_idx in range(num_groups):
        # Get env_ids in this group
        group_start = group_idx * group_n
        group_env_ids = list(range(group_start, group_start + group_n))
        
        # Group by observation
        obs_to_envs = defaultdict(list)
        for env_id in group_env_ids:
            if env_id in current_observations:
                obs = current_observations[env_id]
                obs_to_envs[obs].append(env_id)
        
        # Find duplicates: keep first, sync others to first
        for obs, dup_env_ids in obs_to_envs.items():
            if len(dup_env_ids) > 1:
                # Find a non-duplicate source (env with different obs in same group)
                # If all have same obs, source_id = first duplicate (will reset instead of sync)
                other_envs = [eid for eid in group_env_ids if current_observations.get(eid) != obs]
                
                if other_envs:
                    source_id = random.choice(other_envs) if sync_strategy == 'random' else other_envs[0]
                    for target_id in dup_env_ids[1:]:  # Keep first, sync rest
                        sync_mapping[target_id] = source_id
                else:
                    # All envs in group have same obs - reset all but first to initial state
                    # Use special marker: source_id = -1 means "reset to initial state"
                    for target_id in dup_env_ids[1:]:
                        sync_mapping[target_id] = -1  # Special: reset instead of sync
    
    return sync_mapping
```

**Caller Update** in `ray_trainer.py` `_execute_synchronization()`:

```python
sync_mapping = self.envs.synchronizer.evaluate_sync_policy(
    env_name=self.config.env.env_name,  # Pass environment name
    sync_score_gap=self.config.env.get('sync_score_gap', 2),
    sync_strategy=self.config.env.get('sync_strategy', 'random'),
    group_n=self.config.env.rollout.n,
    current_observations=self.envs.get_current_observations()  # New method needed
)
```

---

## 2. Environment and Group Structure

### 2.1 Configuration Parameters

- `train_batch_size`: Number of unique tasks/prompts per training step
- `env.rollout.n` (group_n): Number of parallel rollouts per task

### 2.2 Total Environments Calculation

```python
# From env_manager.py and main_ppo.py
group_n = config.env.rollout.n if config.env.rollout.n > 0 else 1
num_train_envs = config.data.train_batch_size * config.env.rollout.n
```

**Example**: `train_batch_size=16`, `group_size=8`
- Total environments: `16 * 8 = 128`
- Structure: 16 task groups, each with 8 parallel rollouts

### 2.3 Rollout Behavior (Verified from Code)

**Question**: Does `train_data_size=16` and `group_size=8` mean 16 different goals, each with 8 parallel environments?

**Answer: YES.** Here is the evidence:

#### Evidence 1: Worker Seeding in `AlfworldEnvs.__init__()` (line 234)

```python
for i in range(self.num_processes):  # 128 workers total
    worker = env_worker.remote(config, seed + (i // self.group_n), base_env, ...)
```

- `i // self.group_n` computes which "group" a worker belongs to
- Workers 0-7: `seed + 0` (all share same seed = same game/goal)
- Workers 8-15: `seed + 1` (all share same seed = same game/goal)
- ...and so on for 16 groups

**Each group of 8 workers gets the SAME seed, meaning they start with the SAME game/goal.**

#### Evidence 2: UID Assignment in `vanilla_multi_turn_loop` (lines 1167-1173)

```python
if self.config.env.rollout.n > 0:  # env grouping
    uid_batch = []
    for i in range(batch_size):
        if i % self.config.env.rollout.n == 0:
            uid = str(uuid.uuid4())
        uid_batch.append(uid)
```

- Every `rollout.n` environments share the same `uid`
- This `uid` is used for GRPO advantage computation (grouping trajectories for the same task)

#### Evidence 3: gen_batch Repeat (line 1531)

```python
if is_train:
    gen_batch = gen_batch.repeat(repeat_times=self.config.env.rollout.n, interleave=True)
```

- The batch of 16 prompts is repeated 8 times with interleaving
- Result: prompts [A,A,A,A,A,A,A,A, B,B,B,B,B,B,B,B, ...]

#### Summary: Group Structure

| Config | Value | Meaning |
|--------|-------|---------|
| `train_batch_size` | 16 | 16 unique tasks/goals |
| `rollout.n` | 8 | 8 parallel environments per task |
| Total environments | 128 | 16 groups x 8 envs each |

**Within each group**: All 8 environments pursue the SAME goal (e.g., "put tomato in fridge")
**Across groups**: Each of the 16 groups has a DIFFERENT goal

---

## 3. ALFWorld State Diversity Tracking (Current Implementation)

### 3.1 State Representation

From `get_state_representations` in `AlfWorldEnvironmentManager`:

```python
def get_state_representations(self, mode="action_history"):
    states = []
    for i in range(len(self.current_obs)):
        if self.completed_flags[i]:
            continue  # Skip completed environments
        
        task = self.gamefile[i]  # Task identifier
        
        if mode == "observation":
            states.append((task, self.current_obs[i]))  # (gamefile, observation_text)
        else:
            action_history = tuple(self.current_action_histories[i])
            states.append((task, action_history))  # (gamefile, action_tuple)
    
    return states
```

### 3.2 Diversity Computation

From `_compute_state_diversity` in `rollout_loop.py`:

```python
if hasattr(envs, 'get_state_representations'):
    hashable_states = envs.get_state_representations(mode=mode)
    state_counts = Counter(hashable_states)
    k = len(state_counts)  # Number of unique states
```

### 3.3 Metrics Logged

- `rollout_stats/num_unique_states_by_action`: Unique states by action history
- `rollout_stats/num_unique_states_by_obs`: Unique states by observation text

---

## 4. Deduplication Design for ALFWorld

### 4.1 Trigger Condition (Different from ARC-AGI)

**ARC-AGI Trigger**: Score gap (env with score < max_score - gap is synced)

**ALFWorld Trigger**: Observation Duplication

#### Why Include Gamefile in Observation Comparison?

**Question**: Why not just compare observations directly without gamefile?

**Answer**: Different tasks can have identical observations but require different actions.

**Example**:
- Env A (gamefile: `pick_tomato_from_counter`): Observation = "You see a tomato on the counter"
- Env B (gamefile: `put_tomato_in_fridge`): Observation = "You see a tomato on the counter"

These have **identical observation text** but:
- Env A's goal: Pick up the tomato
- Env B's goal: Put the tomato in the fridge (may already be holding it)

If we only compare observations without gamefile, we would incorrectly identify these as duplicates. But they are pursuing **completely different goals** - they are NOT redundant for training.

**Correct Comparison**: `(gamefile, observation)` tuple ensures we only deduplicate environments that:
1. Have the same task/goal (same gamefile)
2. AND are in the same game state (same observation)

#### Deduplication Should Be Within-Group Only

Since environments within the same group already share the same gamefile (see Section 2.3), we can simplify:
- Only compare observations **within each group**
- Gamefile comparison is implicitly handled by staying within the group

This means: Compare `observation` directly, but only among environments in the same group (indices 0-7, 8-15, etc.).

### 4.2 Implementation: Observation-Based Deduplication Within Groups

**Selected Approach**: Compare observations within each group (environments 0-7, 8-15, etc.)

Rationale:
- Same observation within same group = same game state = redundant for training diversity
- Within-group deduplication ensures we maintain at least one trajectory per task
- Cross-group deduplication would incorrectly mark different tasks as duplicates

**Implementation Logic** (from `_evaluate_alfworld_sync_policy` in Section 1.3):

```python
def evaluate_dedup_policy(self) -> Dict[int, int]:
    """
    Identify duplicate environments within each group.
    Returns: Dict mapping {target_env_id: source_env_id}
    """
    sync_mapping = {}
    
    # Group environments by gamefile (task)
    groups = defaultdict(list)
    for env_id in range(self.num_envs):
        gamefile = self._get_gamefile(env_id)
        groups[gamefile].append(env_id)
    
    for gamefile, env_ids in groups.items():
        # Get observations for this group
        obs_to_envs = defaultdict(list)
        for env_id in env_ids:
            obs = self._current_observations[env_id]
            obs_to_envs[obs].append(env_id)
        
        # Find duplicates within group
        for obs, dup_env_ids in obs_to_envs.items():
            if len(dup_env_ids) > 1:
                # Keep first, mark others as targets
                source_id = dup_env_ids[0]
                for target_id in dup_env_ids[1:]:
                    sync_mapping[target_id] = source_id
    
    return sync_mapping
```

---

## 5. Key Differences from ARC-AGI Sync

| Aspect | ARC-AGI | ALFWorld |
|--------|---------|----------|
| **Trigger** | Score gap (max_score - env_score >= gap) | Observation duplication (same obs in same group) |
| **Scope** | All environments globally | Within task groups only (envs with same gamefile) |
| **Sync Source** | Highest scoring environment | Any environment with different observation in same group |
| **Sync Target** | Low-scoring environments | Duplicate environments (>1 env with same obs) |
| **Goal** | Lift underperformers to match best | Increase trajectory diversity within groups |
| **Edge Case** | N/A | If all envs have same obs, reset extras to initial state |
| **Policy Method** | `_evaluate_arc_sync_policy()` | `_evaluate_alfworld_sync_policy()` |

---

## 6. Design Decisions and Rationale

### 6.1 Deduplication Scope: Within Group Only (DECIDED)

**Decision**: Deduplicate within groups only (not cross-group).

**Rationale**:
- Environments within the same group share the same task (gamefile)
- Cross-group environments have different goals even if observations look similar
- Within-group deduplication ensures we maintain task coverage

### 6.2 Action for Duplicate Environments (DECIDED)

**Decision**: Sync to a different state if available; reset to initial if all identical.

**Implementation**:
- If group has envs with different observations: sync duplicate to one with different obs
- If ALL envs in group have same observation: reset extras to initial state (source_id = -1)

**Rationale**:
- Syncing to a different state is deterministic and produces known-useful trajectories
- Resetting is the fallback when no diverse state exists in the group

### 6.3 Trigger Timing (DECIDED)

**Decision**: Between training steps (like ARC-AGI sync).

**Rationale**:
- Deduplicating mid-rollout would disrupt trajectory collection
- Between-step sync allows clean separation of concerns

### 6.4 State Representation for Comparison (DECIDED)

**Decision**: Use observation text (not action history).

**Rationale**:
- Observation directly represents current game state
- Two envs with same observation ARE in the same state (for training purposes)
- Simpler than tracking and comparing action histories

### 6.5 Remaining Uncertainty: All Environments Identical

**Scenario**: All 8 environments in a group converge to identical observations.

**Current Plan**:
- Keep first environment as-is
- Reset others to initial state (source_id = -1 marker)
- On next rollout, model will explore from initial state

**Alternative to Consider**: Instead of resetting, inject random valid action to perturb state. (Not implemented yet - can add later if needed.)

---

## 7. Implementation Plan

### Phase 1: Track State Information (Already Done)
- `current_action_histories` - tracks action sequences
- `current_obs` - tracks current observations
- `get_state_representations()` - returns hashable states

### Phase 2: Create ALFWorld Deduplication Policy

Create `evaluate_dedup_policy()` in a new `AlfWorldSynchronizer` class or extend existing synchronizer.

### Phase 3: Implement Sync Execution for ALFWorld

Requires:
- `reset_single_env()` - reset specific environment
- `step_single_env_with_memory()` - step specific environment with memory recording
- `replay_actions_on_env()` - replay action sequence

**Note**: ALFWorld environments use Ray actors. Need to implement single-env methods.

### Phase 4: Integration in Training Loop

Add deduplication between training steps, similar to ARC-AGI:

```python
if self.config.env.get('enable_dedup', False):
    sync_frequency = self.config.env.get('sync_frequency', 1)
    if self.global_steps % sync_frequency == 0:
        self._execute_deduplication()
```

---

## 8. Configuration Schema (Proposed)

```yaml
env:
  enable_persistence: true        # Required for deduplication
  enable_dedup: true              # Enable observation deduplication
  dedup_mode: 'within_group'      # 'within_group' or 'cross_group'
  dedup_frequency: 1              # Check every N training steps
  dedup_strategy: 'sync'          # 'sync' (replay actions) or 'reset' (fresh start)
```

---

## 9. Summary

### What We Know
1. **Environment structure**: `train_batch_size * rollout.n` total environments (e.g., 16 x 8 = 128)
2. **Group structure**: Each group of `rollout.n` environments shares the SAME goal/task (same gamefile, same seed)
3. **State diversity**: Already tracked via `get_state_representations()` returning `(gamefile, observation)` or `(gamefile, action_history)`
4. **ARC-AGI sync**: Works and can be extended with environment-specific branches

### Design Decisions (Finalized)
1. **Deduplication scope**: Within-group only (environments with same gamefile)
2. **Trigger condition**: Observation duplication (same observation text within a group)
3. **Action for duplicates**: Sync to a different state if available; reset to initial if all identical
4. **Gamefile in comparison**: Implicitly handled by within-group scope

### Implementation Approach
1. Modify `evaluate_sync_policy()` to accept `env_name` parameter
2. Add `_evaluate_arc_sync_policy()` for ARC-AGI (existing score-based logic)
3. Add `_evaluate_alfworld_sync_policy()` for ALFWorld (observation-based deduplication)
4. Special handling: `source_id = -1` means "reset to initial state" instead of sync

### Areas of Uncertainty
1. **Performance**: Sync operations require Ray actor calls (should be fine)
2. **Determinism**: ALFWorld should be deterministic given same seed and actions
3. **Edge case handling**: When all envs in group are identical, reset extras to initial state

---

## 10. Infrastructure Gap: ALFWorld Single-Env Methods

### Current State

ARC-AGI has single-environment methods (verified in code):
- `ARCEnvironmentManager.reset_single_env()` - Reset specific environment
- `ARCEnvironmentManager.step_single_env_with_memory()` - Step with memory recording
- `ARCEnvironmentManager.replay_actions_on_env()` - Replay action sequence
- `ARCMultiProcessEnv.reset_single_env()` - Low-level reset
- `ARCMultiProcessEnv.step_single_env()` - Low-level step

**ALFWorld currently has NONE of these methods.**

### Required Implementation

To enable synchronization in ALFWorld, we need to add:

1. **AlfworldWorker (Ray actor)**:
   ```python
   def reset_single(self):
       """Reset this specific worker's environment."""
       obs, infos = self.env.reset()
       # ... update internal state ...
       return obs, infos
   ```

2. **AlfworldEnvs (batch manager)**:
   ```python
   def reset_single_env(self, env_id: int):
       """Reset specific environment by calling its Ray actor."""
       future = self.workers[env_id].reset_single.remote()
       obs, info = ray.get(future)
       return obs, info
   
   def step_single_env(self, env_id: int, action: str):
       """Step specific environment."""
       future = self.workers[env_id].step.remote(action)
       return ray.get(future)
   ```

3. **AlfWorldEnvironmentManager**:
   ```python
   def reset_single_env(self, env_id: int):
       """Reset and update manager state."""
       # Call low-level reset
       # Update memory, action histories, observations
       
   def step_single_env_with_memory(self, env_id: int, text_action: str):
       """Step with memory recording."""
       # Project action
       # Call low-level step
       # Record to memory
       # Update state
       
   def replay_actions_on_env(self, env_id: int, action_sequence: List[str]):
       """Replay sequence of actions."""
       # Reset env
       # For each action: step_single_env_with_memory()
   ```

### Complexity Note

ALFWorld uses Ray actors for parallelization. Each `AlfworldWorker` holds one environment. This actually simplifies single-env operations - we just call the specific worker's methods directly.

---

## 11. Next Steps

1. **Verify ALFWorld Determinism**: Same actions from same initial state = same final state?
2. **Implement Single-Env Methods in AlfworldWorker**: Add `reset_single()` method
3. **Implement Single-Env Methods in AlfworldEnvs**: Add `reset_single_env()`, `step_single_env()`
4. **Implement Single-Env Methods in AlfWorldEnvironmentManager**: Higher-level wrappers
5. **Design ALFWorld-Specific Dedup Policy**: Based on observation deduplication
6. **Test with Small Scale**: 2 groups x 2 envs to verify behavior
7. **Integrate into Training Loop**: Add deduplication call between training steps

