# Persistence Step Limits Requirements

## Context
- Persistence mode keeps an environment instance alive across multiple training steps until either `done=True` or a forced reset condition occurs.
- The existing design tracks true episode length with per-worker step counters and aggregates stats via `get_episode_statistics`.

## Q1: Why `hasattr(self.envs, 'get_episode_statistics')`
- The trainer must remain backward compatible with environments that do not implement episode-length tracking.
- The `hasattr` guard lets Webshop and AlfWorld opt in without breaking ARC-AGI, AppWorld, Search, etc.

## New Configuration Requirements
Two mutually exclusive configurations:

### Non-persistent (`env.enable_persistence=False`)
- Required: `env.max_steps=50` (or explicit value) governs steps per training step and per episode since resets always occur.
- Forbidden: `env.max_steps_per_env`, `env.max_steps_per_training`.

### Persistent (`env.enable_persistence=True`)
- Required: `env.max_steps_per_env` and `env.max_steps_per_training`.
  - `max_steps_per_training`: cap on steps per training step (replaces old `max_steps` for persistence).
  - `max_steps_per_env`: hard cap on total steps an environment can take across training steps before forced reset if `done` has not occurred.
- Forbidden: `env.max_steps`.

## Behavioral Rules
- Every worker maintains `episode_step_count` across training steps.
- On each `step()` increment the counter.
- Reset conditions in persistence mode:
  1) If `done=True`, record length and reset on the next training step.
  2) If `episode_step_count >= max_steps_per_env` and `done=False`, force reset and record the length (`max_steps_per_env`) as the episode length.
- Within a training step, `max_steps_per_training` bounds how many loop iterations run before the collector stops for that step.
- Validation remains non-persistent: always use `env.enable_persistence=False` and `env.max_steps` (no `max_steps_per_env`/`max_steps_per_training`).

## Assertions to Enforce
- If `enable_persistence=True`:
  - assert `max_steps_per_env` is set and > 0
  - assert `max_steps_per_training` is set and > 0
  - assert `max_steps` is not set
- If `enable_persistence=False`:
  - assert `max_steps` is set (default 50)
  - assert `max_steps_per_env` is not set
  - assert `max_steps_per_training` is not set

## Impacted Components
- `agent_system/multi_turn_rollout/rollout_loop.py`
  - Use `max_steps_per_training` when persistence is on; keep `max_steps` otherwise.
  - Stop a training step after `max_steps_per_training` iterations, but individual envs may persist.
- `agent_system/environments/env_package/*/envs.py` (Webshop, AlfWorld)
  - Enforce `max_steps_per_env` inside workers: if the counter reaches the cap without `done`, mark completion, record length, set `completed=True`, and reset on next training step.
  - Continue to expose `get_episode_statistics(clear=...)`.
- `agent_system/environments/env_manager.py`
  - Propagate assertions on configuration and pass through stats.
- `verl/trainer/ppo/ray_trainer.py`
  - Maintain `hasattr` guard; integrate new config keys and logging unchanged.
- `verl/trainer/main_ppo.py` and config YAML
  - Add new config fields; enforce mutual exclusion and defaults.
- Example scripts (e.g., `examples/baseline/alfworld/alfworld_group8_grpo_step50_per.sh`)
  - Update to set the correct parameters per mode.

## Backward Compatibility
- Existing non-persistent runs continue with `enable_persistence=False` and `max_steps` (default 50).
- Persistent runs must migrate to `max_steps_per_env` and `max_steps_per_training`; guardrails prevent mixed configs.
- Trainers still skip stats logging for envs without `get_episode_statistics`.

## Open Questions / Uncertainties
- What default values to use for `max_steps_per_env` and `max_steps_per_training` in persistence mode? (Not specified; needs decision.)
- When forcing reset at `max_steps_per_env` without `done`, should reward/info annotate a special terminal cause (e.g., `forced_timeout=True`)? Currently unspecified.
- Should `max_steps_per_env` count include the step that triggers the cap (i.e., `>=` vs `>`)? Proposed: record the cap value when the cap is reached (inclusive).
- Do we log a distinct metric for forced resets vs natural `done`? Not specified; could add for observability.
