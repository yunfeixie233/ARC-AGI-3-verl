# ALFWorld State Diversity Implementation

This document describes the implementation of state diversity tracking for ALFWorld environments in verl-agent.

## Overview

When running multiple parallel ALFWorld environments (e.g., 128 instances), we track:

1. **State Diversity**: Number of unique game states across all environments
2. **State Frequency**: How often each unique state appears

This measures exploration quality during training:
- High diversity = agents exploring different paths
- Low diversity = agents converging to similar behaviors

## State Representation

ALFWorld state is represented as a tuple: `(gamefile, action_history_tuple)`

- **gamefile**: Task identifier (e.g., `pick_and_place_simple-Tomato-Drawer-12/game.tw`)
- **action_history_tuple**: Tuple of all actions taken from episode start

This representation is deterministic: same action sequence from same initial state produces the same game state.

## Design Decisions

1. **Action history tracked separately from memory** - Memory stores formatted `{text_obs, action}` pairs for prompts; action history stores raw action strings for state identification

2. **Log action for each step, compute diversity at end of episode** - Action history updated on every `step()`, diversity calculated once at end of rollout

3. **Diversity computed across all environments** - Even with `group_n > 1`, diversity is global

4. **No hashing** - Full action history tuples used to avoid hash collisions

5. **Persistence mode** - Action histories span training steps (expected behavior)

6. **Completed environments excluded** - Environments with `done=True` are excluded from diversity calculation

## Files to Modify

1. `agent_system/environments/env_manager.py` - Add state tracking to `AlfWorldEnvironmentManager`
2. `agent_system/multi_turn_rollout/rollout_loop.py` - Update `_compute_state_diversity` to support ALFWorld

## Detailed Implementation

See `alfworld-state-diversity-code.md` for complete code specifications.
