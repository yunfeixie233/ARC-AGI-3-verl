# Episode Length Tracking Implementation Plan

## Confirmed Design Decisions

1. **Query Location**: After `multi_turn_loop` in the trainer's main loop (right after line 1172 in `ray_trainer.py`)
2. **Existing `episode_lengths` Behavior**: 
   - **CONFIRMED**: Current `episode_lengths` is reset at the start of each training step
   - It tracks steps within ONE training step only (max = `max_steps`)
   - With persistence mode, this is NOT the true episode length
   - We need a NEW metric for true episode length across training steps
3. **Tracking Scope**: Only completed episodes (not in-progress)
4. **Buffer Management**: Skipped (use simple clear after read)
5. **Backward Compatibility**: 
   - Use `hasattr()` checks before calling new methods
   - Non-Webshop environments continue to work without changes
   - New statistics only collected if environment supports the methods

## Metric Naming Convention

| Metric Name | Description | Persistence Mode |
|-------------|-------------|------------------|
| `rollout_only/episode_length_mean` | Steps in current training step (≤ max_steps) | Always tracked |
| `train/true_episode_length_mean` | Total steps from reset to done (can be > max_steps) | Only with persistence |
| `train/completed_episodes_count` | Number of envs that reached done=True | Only with persistence |

## Implementation Steps

### Step 1: Add Tracking to WebshopWorker

**File**: `agent_system/environments/env_package/webshop/envs.py`

```python
class WebshopWorker:
    def __init__(self, seed, env_kwargs):
        # ... existing init ...
        
        # Episode length tracking for persistence mode
        self.episode_step_count = 0  # Steps in current episode
        self.completed_episode_lengths = []  # Buffer for completed episodes
    
    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        
        # Increment episode step counter
        self.episode_step_count += 1
        
        # ... existing reward remapping ...
        
        if done:
            # Record completed episode length
            self.completed_episode_lengths.append(self.episode_step_count)
            self.completed = True
            info['true_episode_length'] = self.episode_step_count
        
        return obs, reward, done, info
    
    def reset(self, idx, skip_reset=False):
        if skip_reset and self.first_reset_done and self.persistence_enabled:
            if self.completed:
                self.completed = False
                # Fall through to actual reset
            else:
                # Continue same episode, don't reset counter
                obs = self.env.observation
                info = {..., 'did_reset': False}
                return obs, info
        
        # Actual reset: start new episode
        obs, info = self.env.reset(session=idx)
        self.episode_step_count = 0  # Reset counter
        self.completed = False
        # ... rest of reset ...
        return obs, info
    
    def get_episode_statistics(self, clear=True):
        """Get completed episode lengths and optionally clear buffer."""
        lengths = self.completed_episode_lengths.copy()
        if clear:
            self.completed_episode_lengths = []
        return lengths
```

### Step 2: Add Aggregation to WebshopMultiProcessEnv

**File**: `agent_system/environments/env_package/webshop/envs.py`

```python
class WebshopMultiProcessEnv:
    def get_episode_statistics(self, clear=True):
        """Aggregate episode statistics from all workers.
        
        Args:
            clear: If True, clear worker buffers after reading
        
        Returns:
            Dict with episode statistics or None if no completions
        """
        futures = []
        for worker in self._workers:
            future = worker.get_episode_statistics.remote(clear=clear)
            futures.append(future)
        
        results = ray.get(futures)
        
        # Flatten all episode lengths from all workers
        all_episode_lengths = []
        for worker_lengths in results:
            all_episode_lengths.extend(worker_lengths)
        
        if not all_episode_lengths:
            return None
        
        return {
            'episode_lengths': all_episode_lengths,
            'num_completed': len(all_episode_lengths),
            'mean_length': np.mean(all_episode_lengths),
            'min_length': np.min(all_episode_lengths),
            'max_length': np.max(all_episode_lengths),
        }
```

### Step 3: Add Passthrough to WebshopEnvironmentManager

**File**: `agent_system/environments/env_manager.py`

```python
class WebshopEnvironmentManager(EnvironmentManagerBase):
    def get_episode_statistics(self, clear=True):
        """Get episode statistics from underlying environments."""
        if hasattr(self.envs, 'get_episode_statistics'):
            return self.envs.get_episode_statistics(clear=clear)
        return None
```

### Step 4: Integrate into Trainer

**File**: `verl/trainer/ppo/ray_trainer.py`

After line 1172 (after `multi_turn_loop` returns), add:

```python
# Collect persistence mode episode statistics
if hasattr(self.envs, 'get_episode_statistics'):
    episode_stats = self.envs.get_episode_statistics(clear=True)
    if episode_stats is not None:
        metrics.update({
            'train/true_episode_length_mean': float(episode_stats['mean_length']),
            'train/true_episode_length_min': float(episode_stats['min_length']),
            'train/true_episode_length_max': float(episode_stats['max_length']),
            'train/completed_episodes_count': int(episode_stats['num_completed']),
        })
```

## Backward Compatibility Strategy

### 1. Graceful Method Detection
```python
if hasattr(self.envs, 'get_episode_statistics'):
    # New method exists (Webshop with persistence)
    stats = self.envs.get_episode_statistics(clear=True)
else:
    # Old environment (ARC-AGI, AppWorld, etc.) - skip
    stats = None
```

### 2. Safe Statistics Handling
```python
if episode_stats is not None:
    # Only log if there are completed episodes
    metrics.update({...})
# If None or empty, simply don't add metrics (no error)
```

### 3. Environment-Specific Implementation
- **Webshop**: Implements full tracking (with/without persistence)
- **ARC-AGI**: No changes needed, continues to work
- **AppWorld**: No changes needed, continues to work
- **Future envs**: Can opt-in by implementing the method

## Testing Strategy

### Test 1: Basic Tracking (Single Training Step)
```
Setup: 8 envs, non-persistence mode, max_steps=5
Expected:
- 2 envs complete in 3 steps → true_episode_length = 3
- 3 envs complete in 5 steps → true_episode_length = 5
- 3 envs don't complete → no entry in statistics
Result: completed_episodes_count = 5
```

### Test 2: Persistence Mode (Multi Training Step)
```
Training Step 0:
- 8 envs run 5 steps each
- 2 envs complete (env 0 at step 3, env 1 at step 5)
- Statistics: [3, 5]

Training Step 1:
- 6 remaining envs continue
- 3 more complete (env 2 at step 8, env 3 at step 10, env 4 at step 7)
- Statistics: [8, 10, 7]  (relative to their reset)

Training Step 2:
- 3 remaining envs continue
- All 3 complete (total steps: 12, 15, 13)
- Statistics: [12, 15, 13]
```

### Test 3: Backward Compatibility
```
Test with ARC-AGI environment:
- hasattr(envs, 'get_episode_statistics') → False
- No statistics collected
- Training continues normally
- No errors raised
```

### Test 4: Mixed Completion Rates
```
Training Step N:
- Some envs complete quickly (3-5 steps)
- Some envs take many steps (15-20 steps)
- Verify mean, min, max are correct
- Verify completed_episodes_count is accurate
```

## Example Output

```
Training Step 5:
  Metrics:
    rollout_only/episode_length_mean: 5.0    # Steps in THIS training step
    train/true_episode_length_mean: 8.3      # True episode length
    train/true_episode_length_min: 3
    train/true_episode_length_max: 17
    train/completed_episodes_count: 12

Training Step 6:
  Metrics:
    rollout_only/episode_length_mean: 5.0
    train/true_episode_length_mean: 9.1
    train/true_episode_length_min: 4
    train/true_episode_length_max: 19
    train/completed_episodes_count: 15
```

## Comparison: Persistence vs Non-Persistence

### Non-Persistence Mode
```
rollout_only/episode_length_mean: 8.5
train/true_episode_length_mean: 8.5    # Same value
```

### Persistence Mode
```
rollout_only/episode_length_mean: 5.0   # Always ≤ max_steps
train/true_episode_length_mean: 12.3    # Can be much larger
```

This clearly shows the benefit: environments can take longer to complete in persistence mode.

## Code Review Checklist

- [x] WebshopWorker: Add episode_step_count, completed_episode_lengths
- [x] WebshopWorker.step(): Increment counter, record on done
- [x] WebshopWorker.reset(): Reset counter on actual reset
- [x] WebshopWorker.get_episode_statistics(): Return and clear buffer
- [x] WebshopMultiProcessEnv.get_episode_statistics(): Aggregate from workers
- [x] WebshopEnvironmentManager.get_episode_statistics(): Passthrough with hasattr() check
- [x] RayPPOTrainer: Add statistics collection after multi_turn_loop
- [x] RayPPOTrainer: Use hasattr() for backward compatibility
- [x] Backward compatibility verified:
  - ARCEnvironmentManager: Inherits from EnvironmentManagerBase, doesn't implement get_episode_statistics
  - AppWorldEnvironmentManager: Inherits from EnvironmentManagerBase, doesn't implement get_episode_statistics
  - hasattr(self.envs, 'get_episode_statistics') returns False for non-Webshop
  - No errors raised when method doesn't exist
- [ ] Test: Verify with Webshop persistence mode (correct stats) - requires runtime test
- [ ] Test: Verify with Webshop non-persistence mode (stats = rollout_only) - requires runtime test

## Additional Configuration: val_max_steps

A separate `env.val_max_steps` config was added to allow different max steps for training vs validation:

```yaml
env:
  max_steps: 5           # Training: steps per rollout (with persistence)
  val_max_steps: 15      # Validation: total steps per episode (no persistence)
```

**Why separate?**
- Training with persistence: `max_steps=5` means 5 steps per training step, but environment persists
- Validation without persistence: Must complete entire episode in `val_max_steps` steps

**Files modified:**
- `agent_system/multi_turn_rollout/rollout_loop.py`: Uses `max_steps` or `val_max_steps` based on `is_train`
- `verl/trainer/config/ppo_trainer.yaml`: Added `val_max_steps` default
- `agent_system/environments/env_package/webshop/*`: Persistence + episode tracking
- `agent_system/environments/env_package/alfworld/*`: Added persistence + episode tracking (training); validation always resets

## Implementation Complete

All code changes have been implemented. The implementation is backward compatible:

1. **WebshopWorker** tracks episode steps and completed episode lengths
2. **WebshopMultiProcessEnv** aggregates statistics from all workers
3. **WebshopEnvironmentManager** provides passthrough with hasattr() check
4. **RayPPOTrainer** collects and logs statistics with hasattr() guard

Non-Webshop environments (ARC-AGI, AppWorld) continue to work without modification because:
- They don't implement `get_episode_statistics()`
- Trainer uses `hasattr()` check before calling the method
- No statistics are collected/logged for these environments
