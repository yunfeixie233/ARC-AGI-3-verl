# State Diversity Scope Analysis

## Question

When using `state_diversity_by_obs`, does the code count only the repetitions of observations within a single group, or does it also consider differences between different groups?

---

## Short Answer

**The code counts GLOBALLY across ALL environments, but uses `(gamefile, observation)` as the state key.**

This means:
- **Same observation in DIFFERENT groups = DIFFERENT states** (because different gamefiles/tasks)
- **Same observation within SAME group = SAME state** (because same gamefile)

In practice, the state diversity metric measures **within-group** diversity because states from different groups will never match (they have different gamefile prefixes).

---

## Detailed Code Analysis

### 1. How State Representations Are Created

**File**: `agent_system/environments/env_manager.py`, lines 238-280

```python
def get_state_representations(self, mode="action_history"):
    """
    Get hashable state representations for non-completed environments.
    """
    states = []
    for i in range(len(self.current_obs)):
        # Skip completed environments
        if self.completed_flags and i < len(self.completed_flags) and self.completed_flags[i]:
            continue
        
        # Get task identifier (gamefile)
        if (hasattr(self, 'gamefile') and 
            self.gamefile and 
            i < len(self.gamefile) and 
            self.gamefile[i] is not None):
            task = self.gamefile[i]   # <-- KEY: gamefile is part of the state
        else:
            task = "task_{}".format(i)
        
        if mode == "observation":
            # State is (gamefile, observation_text)
            obs_text = self.current_obs[i] if i < len(self.current_obs) else ""
            states.append((task, obs_text))   # <-- Tuple of (gamefile, observation)
        else:
            # State is (gamefile, action_history_tuple)
            action_history = tuple(self.current_action_histories[i])
            states.append((task, action_history))
    
    return states
```

**Key observation**: The state representation is a **tuple of (gamefile, observation)**, not just the observation alone.

### 2. How State Diversity Is Computed

**File**: `agent_system/multi_turn_rollout/rollout_loop.py`, lines 479-525

```python
def _compute_state_diversity(self, envs: EnvironmentManagerBase, mode: str = "action_history"):
    """
    Compute state diversity across all environments at the current step.
    """
    # Get states from ALL environments
    if hasattr(envs, 'get_state_representations'):
        hashable_states = envs.get_state_representations(mode=mode)
        if not hashable_states:
            return 0, {}
    elif hasattr(envs, 'current_obs'):
        # ARC-AGI: Uses grid-based approach
        grids = []
        for obs in envs.current_obs:
            if isinstance(obs, dict) and 'grid' in obs:
                grid = obs['grid']
            else:
                grid = obs
            grids.append(grid)
        hashable_states = [self._grid_to_hashable(g) for g in grids]
    else:
        return 0, {}
    
    # Count occurrences of each unique state GLOBALLY
    state_counts = Counter(hashable_states)
    
    # Number of unique states
    k = len(state_counts)
    
    # Create frequency dict
    sorted_states = sorted(state_counts.items(), key=lambda x: -x[1])
    frequency_dict = {"State_{}".format(i): count for i, (_, count) in enumerate(sorted_states)}
    
    return k, frequency_dict
```

**Key observation**: `Counter(hashable_states)` counts ALL states globally, but since the state includes the gamefile, states from different groups will never match.

### 3. How Groups Are Structured in ALFWorld

**File**: `agent_system/environments/env_package/alfworld/envs.py`, line 234

```python
for i in range(self.num_processes):
    worker = env_worker.remote(config, seed + (i // self.group_n), base_env, dict(worker_env_kwargs))
    self.workers.append(worker)
```

Workers within the same group get the **same seed** (thus same gamefile/task), workers in different groups get different seeds.

---

## Concrete Example

**Setup**: `train_batch_size=2`, `group_size=4`, total 8 environments

| Env Index | Group | Seed | Gamefile (Example) |
|-----------|-------|------|-------------------|
| 0 | 0 | seed+0 | "pick_and_place_apple_123" |
| 1 | 0 | seed+0 | "pick_and_place_apple_123" |
| 2 | 0 | seed+0 | "pick_and_place_apple_123" |
| 3 | 0 | seed+0 | "pick_and_place_apple_123" |
| 4 | 1 | seed+1 | "look_at_obj_in_light_456" |
| 5 | 1 | seed+1 | "look_at_obj_in_light_456" |
| 6 | 1 | seed+1 | "look_at_obj_in_light_456" |
| 7 | 1 | seed+1 | "look_at_obj_in_light_456" |

### Observation Mode State Examples

Suppose after some steps:

| Env | Gamefile | Observation | Full State (tuple) |
|-----|----------|-------------|-------------------|
| 0 | "pick_apple_123" | "You see an apple" | ("pick_apple_123", "You see an apple") |
| 1 | "pick_apple_123" | "You see an apple" | ("pick_apple_123", "You see an apple") |
| 2 | "pick_apple_123" | "You picked up apple" | ("pick_apple_123", "You picked up apple") |
| 3 | "pick_apple_123" | "You picked up apple" | ("pick_apple_123", "You picked up apple") |
| 4 | "look_light_456" | "You see an apple" | ("look_light_456", "You see an apple") |
| 5 | "look_light_456" | "You see a lamp" | ("look_light_456", "You see a lamp") |
| 6 | "look_light_456" | "You see a lamp" | ("look_light_456", "You see a lamp") |
| 7 | "look_light_456" | "You see a lamp" | ("look_light_456", "You see a lamp") |

### State Counting Results

```
Counter results:
("pick_apple_123", "You see an apple"): 2      # envs 0, 1
("pick_apple_123", "You picked up apple"): 2   # envs 2, 3
("look_light_456", "You see an apple"): 1      # env 4
("look_light_456", "You see a lamp"): 3        # envs 5, 6, 7

k = 4 unique states
```

**Important**: Even though env 0 and env 4 both have observation "You see an apple", they are counted as DIFFERENT states because their gamefiles differ.

---

## Why Include Gamefile in State?

### Rationale

Different tasks can have **identical observations but require different actions**.

| Task | Observation | Correct Action |
|------|-------------|----------------|
| "pick apple" | "You see an apple on the counter" | "take apple from counter" |
| "put apple in fridge" | "You see an apple on the counter" | "take apple from counter" |
| "clean counter" | "You see an apple on the counter" | "put apple in drawer" |

Without the gamefile, these would all be counted as the same state, which is misleading for diversity analysis.

### Within-Group Diversity

Since all environments in a group share the same gamefile, the gamefile acts as a **namespace**:
- Within Group 0: Only observations are compared (gamefile is constant)
- Within Group 1: Only observations are compared (gamefile is constant)
- Cross-group: States never match (different gamefiles)

This effectively measures **within-group diversity** while counting globally.

---

## Logged Metrics

**File**: `agent_system/multi_turn_rollout/rollout_loop.py`, lines 1310-1320

```python
if hasattr(envs, 'get_state_representations'):
    # ALFWorld: log both action-history-based and observation-based diversity
    k_action, freq_action = self._compute_state_diversity(envs, mode="action_history")
    self._log_state_diversity_to_wandb(k_action, freq_action, global_step, suffix="_by_action")
    
    k_obs, freq_obs = self._compute_state_diversity(envs, mode="observation")
    self._log_state_diversity_to_wandb(k_obs, freq_obs, global_step, suffix="_by_obs")
```

Metrics logged:
- `rollout_stats/num_unique_states_by_action`: Unique (gamefile, action_history) tuples
- `rollout_stats/num_unique_states_by_obs`: Unique (gamefile, observation) tuples

---

## Implications

### Maximum Possible Diversity

- **Maximum k** = Number of active (non-completed) environments
- If all environments have unique states: `k = num_envs`
- If all environments in each group converged to same state: `k = num_groups`

### Low Diversity Interpretation

If `k` is close to `num_groups`, it means:
- Environments within each group have converged to similar states
- The model is generating similar actions for similar situations
- May indicate exploitation over exploration

### High Diversity Interpretation

If `k` is close to `num_envs`, it means:
- Each environment is in a unique state
- High exploration / variance in agent behavior
- Could indicate diverse policy or early in training

---

## Summary Table

| Aspect | Behavior |
|--------|----------|
| Counting scope | Global (all environments) |
| State representation | (gamefile, observation) for obs mode |
| Cross-group matching | NEVER (different gamefiles) |
| Within-group matching | CAN match (same gamefile) |
| Effective behavior | Within-group diversity measurement |
| Completed envs | Excluded from count |

---

## Code Locations

| Component | File | Lines |
|-----------|------|-------|
| State representation | `agent_system/environments/env_manager.py` | 238-280 |
| Diversity computation | `agent_system/multi_turn_rollout/rollout_loop.py` | 479-525 |
| Wandb logging | `agent_system/multi_turn_rollout/rollout_loop.py` | 527-571 |
| Diversity trigger | `agent_system/multi_turn_rollout/rollout_loop.py` | 1307-1320 |
| Group seeding | `agent_system/environments/env_package/alfworld/envs.py` | 234 |

