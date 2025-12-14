# Episode Length Tracking in Persistence Mode

## Problem Statement

Track how many steps each environment needs to reach `done=True`, accounting for the fact that in persistence mode, an environment may span multiple training steps before completing.

### Without Persistence (Simple Case)
- Each training step: all envs reset
- Each env runs for `max_steps` or until `done=True`
- Episode length = steps within single training step

### With Persistence (Complex Case)
- Training step 0: Env runs for `max_steps=5`, doesn't complete
- Training step 1: Same env continues for `max_steps=5`, doesn't complete
- Training step 2: Same env continues for `max_steps=5`, reaches `done=True` at step 3
- **Total episode length = 5 + 5 + 3 = 13 steps**

## Design Solution

### Core Idea: Per-Worker Step Counter

Each worker (Webshop, now also AlfWorld) maintains its own persistent counter that:
1. Increments on every `step()` call
2. Records the final count when `done=True`
3. Resets to 0 when environment is actually reset

### Architecture

```
┌─────────────────────────────────────────────────────────────┐
│ Training Step N                                              │
│  ┌────────────────────────────────────────────────────────┐ │
│  │ WebshopWorker (Ray Actor)                              │ │
│  │  - episode_step_count: int (persistent across steps)   │ │
│  │  - completed_episode_lengths: List[int] (buffer)       │ │
│  │                                                          │ │
│  │  step():                                                 │ │
│  │    episode_step_count += 1                              │ │
│  │    if done:                                              │ │
│  │      completed_episode_lengths.append(episode_step_count)│ │
│  │      completed = True                                    │ │
│  │                                                          │ │
│  │  reset(skip_reset=True/False):                          │ │
│  │    if did_reset:  # actual reset occurred               │ │
│  │      episode_step_count = 0                             │ │
│  └────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
         │
         │ get_episode_statistics() → [13, 7, 21, ...]
         ↓
┌─────────────────────────────────────────────────────────────┐
│ WebshopMultiProcessEnv                                       │
│   get_episode_statistics():                                  │
│     all_lengths = []                                         │
│     for worker in workers:                                   │
│       lengths = ray.get(worker.get_episode_statistics())    │
│       all_lengths.extend(lengths)                            │
│     return all_lengths                                       │
└─────────────────────────────────────────────────────────────┘
         │
         ↓
┌─────────────────────────────────────────────────────────────┐
│ WebshopEnvironmentManager                                    │
│   After step() or at end of training step:                  │
│     stats = self.envs.get_episode_statistics()              │
│     # stats = [13, 7, 21, 8, ...]                           │
└─────────────────────────────────────────────────────────────┘
         │
         ↓
┌─────────────────────────────────────────────────────────────┐
│ Trainer (RayPPOTrainer)                                      │
│   After training step:                                       │
│     episode_lengths = envs.get_episode_statistics()         │
│     wandb.log({                                              │
│       'env/mean_episode_length': mean(episode_lengths),     │
│       'env/completed_episodes': len(episode_lengths),       │
│       'env/episode_length_histogram': histogram(...)        │
│     })                                                       │
└─────────────────────────────────────────────────────────────┘
```

## Implementation Details

### 1. WebshopWorker Modifications

```python
class WebshopWorker:
    def __init__(self, seed, env_kwargs):
        # ... existing init ...
        
        # Episode tracking
        self.episode_step_count = 0  # Steps in current episode
        self.completed_episode_lengths = []  # Buffer for completed episodes
    
    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        
        # Increment episode step counter
        self.episode_step_count += 1
        
        # ... existing reward remapping ...
        
        if done:
            # Record episode length before marking for reset
            self.completed_episode_lengths.append(self.episode_step_count)
            self.completed = True
            info['episode_length'] = self.episode_step_count  # Also in step info
        
        return obs, reward, done, info
    
    def reset(self, idx, skip_reset=False):
        if skip_reset and self.first_reset_done and self.persistence_enabled:
            if self.completed:
                # Will reset, so prepare to track new episode
                self.completed = False
                # Fall through to reset below
            else:
                # Continuing same episode, don't reset counter
                obs = self.env.observation
                info = {..., 'did_reset': False}
                return obs, info
        
        # Actual reset: start new episode
        obs, info = self.env.reset(session=idx)
        self.episode_step_count = 0  # Reset counter for new episode
        self.completed = False
        # ... rest of reset ...
        return obs, info
    
    def get_episode_statistics(self, clear=True):
        """Get completed episode lengths and optionally clear buffer.
        
        Args:
            clear: If True, clear the buffer after reading
        
        Returns:
            List of episode lengths for completed episodes
        """
        lengths = self.completed_episode_lengths.copy()
        if clear:
            self.completed_episode_lengths = []
        return lengths
```

### 2. WebshopMultiProcessEnv Modifications

```python
class WebshopMultiProcessEnv:
    def get_episode_statistics(self, clear=True):
        """Aggregate episode statistics from all workers.
        
        Args:
            clear: If True, clear worker buffers after reading
        
        Returns:
            Dict with aggregated statistics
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
        
        return {
            'episode_lengths': all_episode_lengths,
            'num_completed': len(all_episode_lengths),
            'mean_length': np.mean(all_episode_lengths) if all_episode_lengths else 0.0,
            'min_length': np.min(all_episode_lengths) if all_episode_lengths else 0,
            'max_length': np.max(all_episode_lengths) if all_episode_lengths else 0,
        }
```

### 3. WebshopEnvironmentManager Modifications

```python
class WebshopEnvironmentManager:
    def get_episode_statistics(self, clear=True):
        """Get episode statistics from underlying environments."""
        return self.envs.get_episode_statistics(clear=clear)
```

### 4. Trainer Integration (RayPPOTrainer)

```python
class RayPPOTrainer:
    def fit(self):
        for epoch in range(self.config.trainer.total_epochs):
            # ... existing training loop ...
            
            # After rollout collection
            total_batch_list, episode_rewards, episode_lengths, success, traj_uid = \
                self.traj_collector.multi_turn_loop(...)
            
            # Collect episode statistics (persistence mode)
            if hasattr(self.envs, 'get_episode_statistics'):
                episode_stats = self.envs.get_episode_statistics(clear=True)
                if episode_stats['num_completed'] > 0:
                    self.logger.log({
                        'train/persistence_episode_length_mean': episode_stats['mean_length'],
                        'train/persistence_episode_length_min': episode_stats['min_length'],
                        'train/persistence_episode_length_max': episode_stats['max_length'],
                        'train/persistence_num_completed_episodes': episode_stats['num_completed'],
                    }, step=global_step)
            
            # ... rest of training loop ...
```

## Statistics Collected

### Per Training Step
- `num_completed_episodes`: Number of envs that reached `done=True` in this training step
- `mean_episode_length`: Average steps to completion (across completed episodes)
- `min_episode_length`: Fastest completion
- `max_episode_length`: Slowest completion

### Aggregated Over Training
- Episode length distribution (histogram)
- Completion rate trend
- Comparison: persistence vs non-persistence episode lengths

## Benefits of This Design

1. **Distributed Tracking**: Each worker tracks independently (no bottleneck)
2. **Persistence-Aware**: Counter persists across training steps
3. **Minimal Overhead**: Simple integer increment per step
4. **Flexible Aggregation**: Can query statistics at any point
5. **Clear Semantics**: Episode length = total steps from reset to done

## Open Questions / Implementation Details

### Q1: When to Query Statistics?
- **Option A**: After each training step in the main loop
  - Pro: Regular updates, easy to implement
  - Con: Might miss episodes if not queried frequently enough
- **Option B**: In `vanilla_multi_turn_loop` after trajectory collection
  - Pro: Natural place, happens every rollout
  - Con: Need to pass through multiple layers
- **Recommendation**: Option A - query in trainer's main loop after each training step

### Q2: Should We Track In-Progress Episode Lengths?
- Currently we only track completed episodes
- Could also track current `episode_step_count` for all envs
- Use case: Monitor how long envs have been running without completion
- **Recommendation**: Add optional `get_current_episode_lengths()` method for monitoring

### Q3: Memory Management for Long Training Runs?
- Workers buffer completed episode lengths
- With 128 envs × 150 epochs, could accumulate thousands of entries
- Current design: `clear=True` by default to prevent memory buildup
- **Recommendation**: Always clear after reading in main loop

### Q4: Validation Environments?
- Val envs should NOT use persistence (for consistency)
- Do we still want to track their episode lengths?
- **Recommendation**: Yes, use same mechanism but always non-persistence mode

### Q5: Integration with Existing Metrics?
- Currently `episode_lengths` in `vanilla_multi_turn_loop` tracks steps within single training step
- New metric: `persistence_episode_length` tracks true episode length
- How to distinguish in logging?
- **Recommendation**: Use different metric names:
  - `train/steps_per_training_step`: Existing (always ≤ max_steps)
  - `train/true_episode_length`: New (can be > max_steps in persistence mode)

## Testing Strategy

1. **Unit Test**: Single worker tracking
   - Reset → step 5 times (no done) → verify counter = 5
   - Continue → step 3 times → done=True → verify recorded length = 8
   - Reset → verify counter = 0

2. **Integration Test**: Multi-step persistence
   - Training step 0: 8 envs, 2 reach done
   - Query stats → verify 2 completed episodes
   - Training step 1: 6 continuing envs, 3 reach done
   - Query stats → verify 3 completed episodes with correct lengths

3. **Comparison Test**: Persistence vs Non-Persistence
   - Run same config with/without persistence
   - Verify episode lengths make sense in both modes

## Example Output

```
Training Step 5:
  - Completed episodes: 12
  - Mean episode length: 8.3 steps
  - Episode length range: [3, 17] steps
  - Distribution:
    3-5 steps:   4 episodes (33%)
    6-10 steps:  6 episodes (50%)
    11-15 steps: 1 episode (8%)
    16+ steps:   1 episode (8%)

Training Step 10:
  - Completed episodes: 15
  - Mean episode length: 9.1 steps
  ...
```
