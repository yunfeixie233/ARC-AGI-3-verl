# Persistence Mode Configuration Design

## Implementation Status: COMPLETE

All features have been implemented in the codebase.

## Problem Statement

### Q1: Why use `hasattr(self.envs, 'get_episode_statistics')`?

This is for **backward compatibility**. Not all environment managers implement `get_episode_statistics()`:
- Webshop and AlfWorld implement it (for persistence tracking)
- ARC-AGI, AppWorld, Sokoban, GymCards, Search do NOT implement it

Using `hasattr()` allows the trainer to gracefully skip episode statistics collection for environments that don't support persistence mode, avoiding runtime errors.

### Q2: Missing Max Episode Length Enforcement

**Implemented**: Added `max_steps_per_env` to force reset when an episode exceeds this limit, even if `done=True` hasn't occurred.

## Reward Structure (Verified)

**Confirmed by code trace**: Both environments use raw reward values that flow directly to GRPO without normalization.

| Environment | Win Reward | Lose Reward | Source |
|-------------|------------|-------------|--------|
| Webshop | `10.0` | `0.0` | `envs.py:71` - `reward = 10.0` when done and success |
| AlfWorld | `10.0` | `0.0` | `envs.py:52` - `reward = 10.0 * float(info['won'])` |

## Configuration Design

### Mode 1: Non-Persistence Mode (`enable_persistence=False` or omitted)

```yaml
env:
  enable_persistence: False  # or omit entirely
  max_steps: 50              # Steps per training step
  val_max_steps: 50          # Steps per validation step
```

### Mode 2: Persistence Mode (`enable_persistence=True`)

```yaml
env:
  enable_persistence: True
  max_steps_per_training: 5    # Steps per training step (rollout loop iterations)
  max_steps_per_env: 50        # Max total steps before forced reset
  val_max_steps: 50            # Validation always non-persistent
  # Optional: Forced reset penalty
  enable_forced_reset_penalty: False  # Default: disabled
  forced_reset_penalty_value: -1.0    # Penalty when max_steps_per_env reached without winning
```

## Config Validation

Implemented in `verl/trainer/main_ppo.py`:

```python
def validate_persistence_config(config):
    enable_persistence = config.env.get('enable_persistence', False)
    
    if enable_persistence:
        # MUST use max_steps_per_training and max_steps_per_env
        assert config.env.get('max_steps_per_training') is not None
        assert config.env.get('max_steps_per_env') is not None
        assert config.env.max_steps_per_env >= config.env.max_steps_per_training
        # CANNOT use max_steps
        if config.env.get('max_steps') is not None:
            raise AssertionError("enable_persistence=True cannot use env.max_steps")
    else:
        # MUST use max_steps
        assert config.env.get('max_steps') is not None
```

## Implementation Details

### 1. New Config Arguments

**NEW arguments** (NOT reusing ARC-AGI's `enable_no_passing_penalty`):
- `enable_forced_reset_penalty`: Episode-level penalty for hitting max_steps_per_env without winning
- `forced_reset_penalty_value`: The penalty value (default: -1.0)

**Why not reuse `no_passing_penalty`?**
- `no_passing_penalty` (ARC-AGI): Step-level, penalizes each step that doesn't increase score
- `forced_reset_penalty` (Webshop/AlfWorld): Episode-level, penalizes failing to complete before max steps

### 2. Forced Reset Penalty Logic

The penalty is ONLY applied when:
1. `max_steps_per_env` is reached AND
2. The episode was not naturally completed (`done=False`) AND
3. The agent did NOT win (no reward earned)

**Webshop** (`envs.py:76-85`):
```python
if self.max_steps_per_env is not None and self.episode_step_count >= self.max_steps_per_env:
    if not done:
        done = True
        info['forced_reset'] = True
        self.forced_reset_count += 1
        if self.enable_forced_reset_penalty and not info['won']:
            reward += self.forced_reset_penalty_value
```

**AlfWorld** (`envs.py:119-131`):
```python
if self.max_steps_per_env is not None and self.episode_step_count >= self.max_steps_per_env:
    if not dones[0]:
        dones = [True]
        info_flat['forced_reset'] = True
        self.forced_reset_count += 1
        if self.enable_forced_reset_penalty and not won:
            info_flat['apply_forced_reset_penalty'] = True
# Penalty applied in AlfworldEnvs.step() when reward == 0
```

### 3. Worker Return Type

`get_episode_statistics()` now returns a Dict:
```python
return {'lengths': lengths, 'forced_resets': forced_count}
```

All callers (WebshopMultiProcessEnv, AlfworldEnvs, EnvironmentManagers) have been updated.

## Files Modified

1. **`verl/trainer/config/ppo_trainer.yaml`** (lines 298-303):
   - Added `max_steps_per_training: null`
   - Added `max_steps_per_env: null`
   - Added `enable_forced_reset_penalty: False`
   - Added `forced_reset_penalty_value: -1.0`

2. **`agent_system/multi_turn_rollout/rollout_loop.py`** (lines 1176-1183):
   - Uses `max_steps_per_training` when `enable_persistence=True`
   - Uses `max_steps` when `enable_persistence=False`

3. **`agent_system/environments/env_package/webshop/envs.py`**:
   - WebshopWorker: Added `max_steps_per_env`, `enable_forced_reset_penalty`, `forced_reset_penalty_value`, `forced_reset_count`
   - Updated `step()` to force reset and apply penalty
   - Updated `get_episode_statistics()` to return Dict with `forced_resets`
   - WebshopMultiProcessEnv: Updated aggregation to include `forced_resets`

4. **`agent_system/environments/env_package/alfworld/envs.py`**:
   - AlfworldWorker: Same changes as WebshopWorker
   - AlfworldEnvs: Passes config to workers, applies penalty in `step()`
   - Updated `get_episode_statistics()` to return Dict with `forced_resets`

5. **`agent_system/environments/env_manager.py`**:
   - Updated webshop section to pass `max_steps_per_env`, `enable_forced_reset_penalty`, `forced_reset_penalty_value`
   - Updated alfworld section to pass same config

6. **`verl/trainer/main_ppo.py`**:
   - Added `validate_persistence_config()` function
   - Called before `make_envs()`

7. **`verl/trainer/ppo/ray_trainer.py`** (line 1183):
   - Added `train/forced_resets_count` metric logging

## Metrics Logged

| Metric | Description |
|--------|-------------|
| `train/true_episode_length_mean` | Mean steps across completed episodes (natural + forced) |
| `train/true_episode_length_min` | Minimum episode length |
| `train/true_episode_length_max` | Maximum episode length |
| `train/completed_episodes_count` | Total completed episodes |
| `train/forced_resets_count` | Episodes that hit max_steps_per_env |

## Migration Guide

### Old Config (WILL FAIL with persistence):
```bash
env.max_steps=50 \
+env.enable_persistence=True
```
**Error**: `AssertionError: enable_persistence=True cannot use env.max_steps`

### New Config (Correct):
```bash
env.max_steps_per_training=10 \
env.max_steps_per_env=50 \
env.val_max_steps=50 \
+env.enable_persistence=True
# Optional:
+env.enable_forced_reset_penalty=True
```

## Example Configurations

### Webshop with Persistence
```bash
python3 -m verl.trainer.main_ppo \
    env.env_name=webshop \
    +env.enable_persistence=True \
    env.max_steps_per_training=5 \
    env.max_steps_per_env=50 \
    env.val_max_steps=50 \
    +env.enable_forced_reset_penalty=True \
    env.forced_reset_penalty_value=-1.0
```

### AlfWorld with Persistence
```bash
python3 -m verl.trainer.main_ppo \
    env.env_name=alfworld/AlfredTWEnv \
    +env.enable_persistence=True \
    env.max_steps_per_training=10 \
    env.max_steps_per_env=100 \
    env.val_max_steps=50
```

### Without Persistence (Original)
```bash
python3 -m verl.trainer.main_ppo \
    env.env_name=webshop \
    env.max_steps=50 \
    env.val_max_steps=50
```

## Design Decisions Summary

| Issue | Decision |
|-------|----------|
| Forced Reset Penalty Config | NEW: `enable_forced_reset_penalty`, `forced_reset_penalty_value` (NOT reusing ARC's `no_passing_penalty`) |
| Penalty Default Value | `-1.0` (10% of win reward=10.0) |
| Penalty Condition | Only when: forced reset AND agent did NOT win |
| Grouped Env Sync | Independent reset (correct for GRPO) |
| Worker Return Type | Changed to Dict (Option A) |
| Old Config Handling | Raise AssertionError (strict) |
