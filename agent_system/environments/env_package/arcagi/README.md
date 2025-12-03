# ARC-AGI-3 Environment for VERL-Agent

This package provides a gym-style wrapper for the ARC-AGI-3 environment, allowing it to be used within the verl-agent framework.

## Overview

The `ARCEnv` class wraps the ARC-AGI-3 REST API in a standard gym environment interface, supporting:
- Standard gym methods: `reset()`, `step()`, `render()`
- Multiple observation modes: 'rgb_array', 'grid', 'both', 'list', 'state'
- Text action parsing with coordinate support for click actions
- API session management

## Key Components

### ARCEnv
The main environment class that:
- Manages API communication with the ARC-AGI-3 server
- Handles game session lifecycle (scorecard, reset, actions)
- Provides multiple rendering modes for observations
- Supports ACTION6 (click) with x,y coordinates

### arc_agi_projection
A projection function that converts text actions to the environment's action format:
- Supports multiple coordinate formats: "(4, 32)", "[4, 32]", with or without <answer> tags
- Validates that x,y are between 0 and 63 (inclusive)
- Raises ValueError for invalid formats or out-of-bounds coordinates
- Returns action IDs, validity flags, and action data (x,y coordinates for clicks)

## Usage

### Basic Usage
```python
from agent_system.environments.env_package.arcagi import ARCEnv

# Create environment
env = ARCEnv(mode='both', game_id='lp85')

# Reset to start new game
obs, info = env.reset()

# Execute actions
obs, reward, done, info = env.step(action_id)
```

### With Text Action Parsing
```python
from agent_system.environments.env_package.arcagi import arc_agi_projection

# Parse text actions - requires <think>...</think><answer>(x, y)</answer> format
text_actions = [
    "<think>Analyzing...</think><answer>(4, 32)</answer>",
    "<think>The target is at position 10,20</think><answer>(10, 20)</answer>",
]
# Returns 4 values: actions, valids, action_data, error_messages
# Invalid actions get fallback values instead of raising errors
actions, valids, action_data, error_msgs = arc_agi_projection(text_actions)

# Execute the action with coordinates
obs, reward, done, info = env.step(actions[0], action_data[0])

# Check if action was valid
if not valids[0]:
    print(f"Action was invalid: {error_msgs[0]}")
```

## Observation Modes

- `'rgb_array'`: Returns game grid as RGB image (numpy array)
- `'grid'`: Returns raw grid data as numpy array
- `'both'`: Returns dict with both 'image' and 'grid' keys
- `'list'`: Returns grid as list of string rows with emoji representations
- `'state'`: Returns processed grid as numpy array

## Action Space

| Action ID | Name    | Description                  |
|-----------|---------|------------------------------|
| 0         | RESET   | Reset the game              |
| 1         | ACTION1 | Up                          |
| 2         | ACTION2 | Down                        |
| 3         | ACTION3 | Left                        |
| 4         | ACTION4 | Right                       |
| 5         | ACTION5 | Space/Enter                 |
| 6         | ACTION6 | Click (requires x,y coords) |

## Environment Configuration

Required environment variables:
- `ARC_API_KEY`: Your ARC-AGI-3 API key

Optional parameters:
- `root_url`: API endpoint (defaults to "https://three.arcprize.org" for production, or respects SCHEME/HOST/PORT env vars for development)
- `game_id`: Specific game to play (defaults to random selection)
- `mode`: Observation mode (defaults to 'both')

## Testing

Run the test script to verify the environment works correctly:
```bash
cd agent_system/environments/env_package/arcagi
python run_test.py
```

This will:
1. Connect to the ARC-AGI-3 production server (https://three.arcprize.org)
2. Initialize the environment with game 'lp85'
3. Click at coordinates (4, 32) five times
4. Save images after each click to `test_outputs/`
5. Test different rendering modes

For development server testing, set environment variables:
```bash
export SCHEME=http
export HOST=localhost
export PORT=8001
# Then run the test
python run_test.py
```

## Integration with VERL-Agent

To integrate with the verl-agent framework:

1. The environment follows the `BaseDiscreteActionEnv` interface
2. Use `arc_agi_projection` in your environment manager to convert text actions
3. Handle the action data for ACTION6 coordinates

Note: Multi-process support (`ARCMultiProcessEnv`) is planned for future implementation.
