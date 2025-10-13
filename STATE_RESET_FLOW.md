# State-Based Reset Flow Diagram

## Comparison: Before vs After

### BEFORE (Original Implementation)
```
Step 0: Environment.reset() -> state="NOT_PLAYED"
  |
  v
Step 1: LLM generates action -> Execute -> state="PLAYING"
  |
  v
Step 2: LLM generates action -> Execute -> state="PLAYING"
  |
  v
Step 3: LLM generates action -> Execute -> state="GAME_OVER"
  |
  v
Step 4: LLM generates action -> Execute (invalid/wasted) -> state="GAME_OVER"
  |
  v
Step 5: LLM generates action -> Execute (invalid/wasted) -> state="GAME_OVER"
  |
  v
... continues wasting LLM calls until max_steps ...
```

### AFTER (New Implementation - Mimics random_agent)
```
Step 0: Environment.reset() -> state="NOT_PLAYED"
  |
  v
Step 1: Check state="NOT_PLAYED" -> AUTO RESET (action=0) -> state="PLAYING"
        (LLM action ignored, saves inference cost)
  |
  v
Step 2: Check state="PLAYING" -> Use LLM action -> Execute -> state="PLAYING"
  |
  v
Step 3: Check state="PLAYING" -> Use LLM action -> Execute -> state="GAME_OVER"
  |
  v
Step 4: Check state="GAME_OVER" -> AUTO RESET (action=0) -> state="PLAYING"
        (LLM action ignored, game restarts automatically)
  |
  v
Step 5: Check state="PLAYING" -> Use LLM action -> Execute -> state="PLAYING"
  |
  v
... continues productively until WIN or max_steps ...
```

## State Transition Table

| Current State | Condition | Action Taken | Next State |
|--------------|-----------|--------------|------------|
| NOT_PLAYED | Always | Auto RESET (0) | PLAYING |
| PLAYING | LLM action valid | Execute LLM action | PLAYING or GAME_OVER or WIN |
| GAME_OVER | Always | Auto RESET (0) | PLAYING |
| WIN | Done flag set | Episode ends | - |

## Code Flow in ARCEnvironmentManager.step()

```python
def step(self, text_actions: List[str]):
    # 1. Project text actions to numeric actions
    actions, valids, action_data_list = self.projection_f(text_actions)
    
    # 2. CHECK STATE AND OVERRIDE IF NEEDED (NEW LOGIC)
    for i in range(len(actions)):
        if self.current_states[i] in ['NOT_PLAYED', 'GAME_OVER']:
            # Override: Use RESET instead of LLM action
            actions[i] = 0           # RESET action
            action_data_list[i] = None
            valids[i] = True
            # LLM-generated action is discarded
    
    # 3. Execute action in environment
    next_obs_list, reward_list, done_list, info_list = self.envs.step(...)
    
    # 4. Update state tracking for next step
    self.current_states = [info.get('state', 'NOT_PLAYED') for info in info_list]
    
    return next_observations, rewards, dones, info_list
```

## Parallel Environment Example

With 4 parallel environments:

```
Time T:
Env 0: state="PLAYING"    -> Use LLM action
Env 1: state="GAME_OVER"  -> Auto RESET (action=0)
Env 2: state="PLAYING"    -> Use LLM action  
Env 3: state="NOT_PLAYED" -> Auto RESET (action=0)

Time T+1:
Env 0: state="GAME_OVER"  -> Auto RESET (action=0)
Env 1: state="PLAYING"    -> Use LLM action
Env 2: state="WIN"        -> Episode done
Env 3: state="PLAYING"    -> Use LLM action
```

Each environment's state is tracked independently in `self.current_states[]`.

## Key Benefits

1. **Efficiency**: No wasted LLM inference when reset is needed
2. **Automatic Recovery**: Game restarts automatically after GAME_OVER
3. **Matches Reference**: Behavior identical to official random_agent.py
4. **Clean Implementation**: State checking happens before action execution

## Reference: random_agent.py Logic

```python
def choose_action(self, frames: list[FrameData], latest_frame: FrameData) -> GameAction:
    if latest_frame.state in [GameState.NOT_PLAYED, GameState.GAME_OVER]:
        # if game is not started (at init or after GAME_OVER) we need to reset
        action = GameAction.RESET
    else:
        # else choose a random action that isnt reset
        action = random.choice([a for a in GameAction if a is not GameAction.RESET])
    return action
```

Our implementation applies this same logic at the environment manager level.
