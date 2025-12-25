# ALFWorld State Diversity - Code Implementation

This document provides detailed code specifications for implementing state diversity tracking in ALFWorld.

---

## 1. AlfWorldEnvironmentManager Changes

**File**: `agent_system/environments/env_manager.py`

### 1.1 Add New Attributes in `__init__`

Add these lines after `self.tasks = []`:

```python
# Action history tracking for state diversity
self.current_action_histories = []  # List[List[str]] - one list per environment
self.current_obs = []               # List[str] - current text observations
self.completed_flags = []           # List[bool] - track which envs are done
```

### 1.2 Modify `reset` Method

Add initialization in the `if not skip_reset:` block, after `self.extract_task(text_obs)`:

```python
# Initialize action histories and completed flags
self.current_action_histories = [[] for _ in range(len(text_obs))]
self.completed_flags = [False for _ in range(len(text_obs))]
```

Add clearing in the `else:` block (skip_reset mode), inside the `if 'did_reset' in info and info['did_reset']:` check:

```python
# Clear action history and reset completed flag for reset environments
self.current_action_histories[i] = []
self.completed_flags[i] = False
echo $CUDA_VISIBLE_DEVICES
# Update gamefile for the reset environment
if 'extra.gamefile' in info and info['extra.gamefile'] is not None:
    self.gamefile[i] = info['extra.gamefile']
```

Add observation tracking after `self.pre_text_obs = text_obs`:

```python
self.current_obs = text_obs
```

### 1.3 Modify `step` Method

Add action history tracking after `text_obs, image_obs, rewards, dones, infos = self.envs.step(actions)`:

```python
# Update action histories
for i, action in enumerate(actions):
    self.current_action_histories[i].append(action)
```

Add observation tracking after `self.pre_text_obs = text_obs`:

```python
self.current_obs = text_obs
```

Add completed flag marking and persistence mode cleanup:

```python
# Mark completed environments for state diversity exclusion (both modes)
for i, done in enumerate(dones):
    if done:
        self.completed_flags[i] = True

# Clear memory and action history in persistence mode only
# (in non-persistence mode, everything is reset on next reset() call anyway)
if self.persistence_enabled:
    for i, done in enumerate(dones):
        if done:
            self.memory.clear_single_env(i)
            self.current_action_histories[i] = []
```

### 1.4 Add New Method: `get_state_representations`

Add this method to `AlfWorldEnvironmentManager`:

```python
def get_state_representations(self, mode="action_history"):
    """
    Get hashable state representations for non-completed environments.
    
    Args:
        mode: "action_history" (default) or "observation"
            - action_history: State is (gamefile, action_history_tuple)
            - observation: State is (gamefile, observation_text)
    
    Completed environments (done=True) are excluded from diversity calculation.
    
    Returns:
        List[Tuple]: One tuple per active environment
    """
    # Guard: Return empty if not initialized
    if not self.current_obs or not self.current_action_histories:
        return []
    
    states = []
    for i in range(len(self.current_obs)):
        # Skip completed environments
        if self.completed_flags and i < len(self.completed_flags) and self.completed_flags[i]:
            continue
        
        # Get task identifier
        if (hasattr(self, 'gamefile') and 
            self.gamefile and 
            i < len(self.gamefile) and 
            self.gamefile[i] is not None):
            task = self.gamefile[i]
        else:
            task = "task_{}".format(i)
        
        if mode == "observation":
            # Use observation text as state
            obs_text = self.current_obs[i] if i < len(self.current_obs) else ""
            states.append((task, obs_text))
        else:
            # Default: use action history as state
            action_history = tuple(self.current_action_histories[i])
            states.append((task, action_history))
    
    return states
```

---

## 2. rollout_loop.py Changes

**File**: `agent_system/multi_turn_rollout/rollout_loop.py`

### 2.1 Modify `_compute_state_diversity` Method

Replace the existing method with:

```python
def _compute_state_diversity(self, envs):
    """
    Compute state diversity across all environments.
    
    Supports:
    - ALFWorld: Uses get_state_representations() for (gamefile, action_history) tuples
    - ARC-AGI: Uses current_obs grids converted to hashable tuples
    
    Returns:
        Tuple of (k, frequency_dict) where:
            - k: Number of unique states
            - frequency_dict: Dict mapping state label to count
    """
    # Check for ALFWorld-specific method first
    if hasattr(envs, 'get_state_representations'):
        hashable_states = envs.get_state_representations()
        if not hashable_states:
            return 0, {}
    elif hasattr(envs, 'current_obs'):
        # ARC-AGI grid-based approach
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
    
    state_counts = Counter(hashable_states)
    k = len(state_counts)
    sorted_states = sorted(state_counts.items(), key=lambda x: -x[1])
    frequency_dict = {"State_{}".format(i): count for i, (_, count) in enumerate(sorted_states)}
    
    return k, frequency_dict
```

### 2.2 Update Trigger Condition in `vanilla_multi_turn_loop`

Replace the existing trigger with code that logs both action-history-based and observation-based diversity for ALFWorld:

```python
# Compute and log state diversity across all environments
if hasattr(envs, 'get_state_representations'):
    # ALFWorld: log both action-history-based and observation-based diversity
    k_action, freq_action = self._compute_state_diversity(envs, mode="action_history")
    self._log_state_diversity_to_wandb(k_action, freq_action, global_step, suffix="_by_action")
    
    k_obs, freq_obs = self._compute_state_diversity(envs, mode="observation")
    self._log_state_diversity_to_wandb(k_obs, freq_obs, global_step, suffix="_by_obs")
elif hasattr(envs, 'current_obs'):
    # ARC-AGI: grid-based diversity only
    k, frequency_dict = self._compute_state_diversity(envs)
    self._log_state_diversity_to_wandb(k, frequency_dict, global_step)
```

This logs two metrics for ALFWorld:
- `rollout_stats/num_unique_states_by_action`: Number of unique states based on action history
- `rollout_stats/num_unique_states_by_obs`: Number of unique states based on observation text

---

## 3. Complete Modified `AlfWorldEnvironmentManager`

For reference, here is the complete modified class:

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
        self.current_action_histories = []
        self.current_obs = []
        self.completed_flags = []
    
    def reset(self, kwargs):
        print("[DEBUG] AlfWorldEnvironmentManager.reset(): Starting")
        print("[DEBUG] AlfWorldEnvironmentManager.reset(): About to call self.envs.reset()")
        
        skip_reset = self.persistence_enabled and self.first_reset_done
        text_obs, image_obs, infos = self.envs.reset(skip_reset=skip_reset)
        print("[DEBUG] AlfWorldEnvironmentManager.reset(): self.envs.reset() completed, got {} observations".format(len(text_obs)))
        
        if not skip_reset:
            # First reset: initialize everything
            self.gamefile = parse_gamefile(infos)
            self.memory.reset(batch_size=len(text_obs))
            self.tasks = []
            self.extract_task(text_obs)
            
            # Initialize action histories and completed flags
            self.current_action_histories = [[] for _ in range(len(text_obs))]
            self.completed_flags = [False for _ in range(len(text_obs))]
        else:
            # Mixed: update tasks for environments that actually reset
            for i, info in enumerate(infos):
                if 'did_reset' in info and info['did_reset']:
                    self.tasks[i] = self._extract_single_task(text_obs[i])
                    self.memory.clear_single_env(i)
                    # Clear action history and reset completed flag
                    self.current_action_histories[i] = []
                    self.completed_flags[i] = False
                    # Update gamefile for the reset environment
                    if 'extra.gamefile' in info and info['extra.gamefile'] is not None:
                        self.gamefile[i] = info['extra.gamefile']
        
        self.pre_text_obs = text_obs
        self.current_obs = text_obs
        
        if skip_reset:
            full_text_obs = self._build_text_obs_mixed(text_obs, self.envs.get_admissible_commands, infos)
        else:
            full_text_obs = self.build_text_obs(text_obs, self.envs.get_admissible_commands, init=True)
        
        print("[DEBUG] AlfWorldEnvironmentManager.reset(): Completed successfully")
        self.first_reset_done = True
        return {'text': full_text_obs, 'image': image_obs, 'anchor': text_obs}, infos
    
    def step(self, text_actions):
        actions, valids = self.projection_f(text_actions, self.envs.get_admissible_commands)
        text_obs, image_obs, rewards, dones, infos = self.envs.step(actions)
        
        # Update action histories
        for i, action in enumerate(actions):
            self.current_action_histories[i].append(action)
        
        self.memory.store({'text_obs': self.pre_text_obs, 'action': actions})
        self.pre_text_obs = text_obs
        self.current_obs = text_obs

        full_text_obs = self.build_text_obs(text_obs, self.envs.get_admissible_commands)
        if 'extra.gamefile' not in infos[0] or infos[0]['extra.gamefile'] is None:
            infos = set_gamefile(infos, self.gamefile)

        # add action_valid to infos
        for i, info in enumerate(infos):
            info['is_action_valid'] = to_numpy(valids[i])
        
        # Mark completed environments for state diversity exclusion (both modes)
        for i, done in enumerate(dones):
            if done:
                self.completed_flags[i] = True
        
        # Clear memory and action history in persistence mode only
        if self.persistence_enabled:
            for i, done in enumerate(dones):
                if done:
                    self.memory.clear_single_env(i)
                    self.current_action_histories[i] = []

        next_observations = {'text': full_text_obs, 'image': image_obs, 'anchor': text_obs}
        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos
    
    def get_state_representations(self):
        """
        Get hashable state representations for non-completed environments.
        """
        if not self.current_obs or not self.current_action_histories:
            return []
        
        states = []
        for i in range(len(self.current_obs)):
            if self.completed_flags and i < len(self.completed_flags) and self.completed_flags[i]:
                continue
            
            if (hasattr(self, 'gamefile') and 
                self.gamefile and 
                i < len(self.gamefile) and 
                self.gamefile[i] is not None):
                task = self.gamefile[i]
            else:
                task = "task_{}".format(i)
            
            action_history = tuple(self.current_action_histories[i])
            states.append((task, action_history))
        
        return states

    # ... rest of existing methods unchanged ...
```

---

## 4. Edge Cases and Guards

### 4.1 Before `reset()` is Called

The `get_state_representations()` method guards against this:

```python
if not self.current_obs or not self.current_action_histories:
    return []
```

### 4.2 Index Bounds Check

The method includes bounds checking for `completed_flags`:

```python
if self.completed_flags and i < len(self.completed_flags) and self.completed_flags[i]:
    continue
```

### 4.3 Gamefile Fallback

If gamefile is not available (should not happen in practice):

```python
task = "task_{}".format(i)
```

---

## 5. Summary of Changes

| File | Changes |
|------|---------|
| `env_manager.py` | Add 3 attributes, modify `reset()`, modify `step()`, add `get_state_representations()` |
| `rollout_loop.py` | Modify `_compute_state_diversity()`, update trigger condition |

| Lines of Code | Estimate |
|---------------|----------|
| `env_manager.py` | ~35 lines added/modified |
| `rollout_loop.py` | ~15 lines modified |

