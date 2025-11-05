# Synchronizer Function Explanations

## Question: What are clear_old_sequences and set_training_step used for?

### 1. clear_old_sequences(keep_steps)

**Purpose**: Prevent unbounded memory growth of action sequences.

**Why Needed**:
With persistence enabled, environments accumulate actions across many training steps:
- Training Step 1: 20 actions recorded
- Training Step 2: 40 actions total (20 from step 1 + 20 from step 2)
- Training Step 10: 200 actions total
- Training Step 100: 2000 actions total

Without clearing, action sequences grow forever, consuming memory.

**What It Does**:
```python
def clear_old_sequences(self, keep_steps: int):
    """
    Clear action sequences from training steps older than keep_steps.
    
    Example:
        Current training step: 50
        keep_steps: 10
        cutoff_step: 50 - 10 = 40
        
        For each environment:
            Keep only actions where training_step > 40
            Discard actions from steps 1-40
    """
    cutoff_step = self._current_training_step - keep_steps
    
    for env_id in self._action_sequences:
        self._action_sequences[env_id] = [
            action for action in self._action_sequences[env_id]
            if action.training_step > cutoff_step
        ]
```

**When Called**:
After each synchronization execution (line 1050 in ray_trainer.py):
```python
sync_stats = self.envs.synchronizer.execute_sync(...)
keep_steps = self.config.env.get('sync_keep_history_steps', 10)
self.envs.synchronizer.clear_old_sequences(keep_steps)
```

**Example**:
```
Training Step 50:
- keep_steps = 10
- Actions from steps 41-50 are kept
- Actions from steps 1-40 are discarded

For env_0:
  Before clear: 500 actions (from steps 1-50)
  After clear: 100 actions (from steps 41-50, ~10 actions per step)
```

**Memory Savings**:
```
Without clearing (after 100 steps):
- 8 envs × 100 steps × 20 actions/step = 16,000 action records
- ~3.2 MB memory

With clearing (keep_steps=10):
- 8 envs × 10 steps × 20 actions/step = 1,600 action records
- ~0.32 MB memory (10x reduction)
```

### 2. set_training_step(step)

**Purpose**: Track which training step we're currently on, used for action timestamping and sequence cleaning.

**Why Needed**:
Each `ActionRecord` needs to know which training step it was created in:
```python
@dataclass
class ActionRecord:
    ...
    training_step: int  # Which training iteration this action was taken
```

This is used by:
1. `clear_old_sequences()` - to determine which actions are "old"
2. `record_action()` - to timestamp each action with training step

**What It Does**:
```python
def set_training_step(self, step: int):
    """Update current training step counter."""
    self._current_training_step = step
```

**When Called**:
Before synchronization execution (line 1024 in ray_trainer.py):
```python
self.envs.synchronizer.set_training_step(self.global_steps)
```

**Data Flow**:
```
RayPPOTrainer.fit():
  global_steps = 1
  ├─ Rollout + Training
  ├─ synchronizer.set_training_step(1)
  ├─ Execute sync
  └─ Actions recorded with training_step=1

  global_steps = 2
  ├─ Rollout + Training
  ├─ synchronizer.set_training_step(2)
  ├─ Execute sync
  └─ Actions recorded with training_step=2
  
  ...
  
  global_steps = 50
  ├─ synchronizer.set_training_step(50)
  ├─ Execute sync
  ├─ clear_old_sequences(keep_steps=10)
  └─ Only actions with training_step > 40 are kept
```

**Alternative Design** (Not Used):
We could pass training_step as parameter to record_action() every time, but set_training_step() is cleaner:
- Set once per training step
- All subsequent record_action() calls use the same value
- Less parameter passing

## Summary

Both functions work together to manage memory:

1. **set_training_step()**: Marks which training iteration we're in
2. **clear_old_sequences()**: Removes old actions based on training step

**Together they ensure**:
- Action sequences don't grow forever (bounded memory)
- Only recent actions are kept for potential synchronization
- Old actions (from many steps ago) are discarded to save memory

**Configuration**:
```yaml
env:
  sync_keep_history_steps: 10  # Keep last 10 training steps of actions
```

With this setting, if synchronization happens at step 50, only actions from steps 41-50 are retained. This is sufficient because:
- Synchronization uses action sequences from current or recent steps
- Very old action sequences (from 49+ steps ago) are unlikely to be used
- Keeps memory usage bounded even during very long training runs

