# Transferring ARC-AGI Persistence Training to Webshop

## Overview

This document explains how ARC-AGI trains without deleting previous environments (persistence mode), analyzes the current Webshop training reward structure, and proposes modifications to apply persistence-based training to Webshop.

---

## Step 1: Understanding ARC-AGI Persistence Training

### 1.1 How Persistence Works in ARC-AGI

ARC-AGI implements environment persistence through multiple layers:

#### Environment Layer (`agent_system/environments/env_package/arcagi/envs.py`)

The `ARCEnv` class supports persistence via the `persistence_enabled` flag (line 112):

```python
self.persistence_enabled = kwargs.get('persistence_enabled', False)
self.first_reset_done = False
```

The `reset()` method (lines 305-369) implements skip-reset logic:

```python
def reset(self, seed=None, skip_reset=False):
    # Persistence path: skip reset if enabled and already initialized
    if skip_reset and self.first_reset_done and self.persistence_enabled:
        # Return current state without API call
        obs = self.render(self.mode)
        frame = ARCFrameData.from_dict(self.current_frame)
        info = {...}
        return obs, info
    
    # Normal reset path: open scorecard and initialize
    ...
```

#### Multi-Process Environment (`ARCMultiProcessEnv`)

The `ARCMultiProcessEnv.reset()` method (lines 771-804) passes the `skip_reset` flag to all workers:

```python
def reset(self, skip_reset=False):
    # Generate seeds
    seeds = np.random.randint(...)
    
    # Send reset commands with skip_reset flag
    futures = []
    for i, worker in enumerate(self.workers):
        future = worker.reset.remote(seeds[i], skip_reset=skip_reset)
        futures.append(future)
```

#### Environment Manager Layer (`agent_system/environments/arc_env_manager.py`)

The `ARCEnvironmentManager.reset()` method (lines 70-151) coordinates persistence:

```python
def reset(self, kwargs):
    # Determine if we should skip reset (persistence mode after first reset)
    skip_reset = self.persistence_enabled and self.first_reset_done
    
    # Call environment reset with skip flag
    obs_list, info_list = self.envs.reset(skip_reset=skip_reset)
    
    # Only reset memory if NOT persisting
    if not skip_reset:
        self.memory.reset(batch_size=len(obs_list))
    
    # Format observations: init=True only on actual reset
    observations = self._format_observations(obs_list, info_list, init=(not skip_reset))
    
    # Mark that first reset is complete
    self.first_reset_done = True
```

Key behaviors:
1. First training step: Full reset, memory cleared
2. Subsequent training steps: Skip reset, preserve memory, continue from current state
3. Memory contains action history from all previous training steps
4. Observations include history context from preserved memory

### 1.2 Rollout Loop (`agent_system/multi_turn_rollout/rollout_loop.py`)

The `vanilla_multi_turn_loop()` method (lines 1096-1309) implements the training loop:

```python
def vanilla_multi_turn_loop(self, gen_batch, actor_rollout_wg, envs, global_step=0):
    batch_size = len(gen_batch.batch)
    
    # Initial observations from the environment
    obs, infos = envs.reset(kwargs=gen_batch.non_tensor_batch.pop('env_kwargs', None))
    
    # Initialize tracking
    is_done = np.zeros(batch_size, dtype=bool)
    episode_rewards = np.zeros(batch_size, dtype=np.float32)
    
    # Trajectory collection loop
    for _step in range(self.config.env.max_steps):
        # Generate action, step environment, collect data
        ...
        
        # Update done states
        is_done = np.logical_or(is_done, dones)
        
        # Break if all environments are done
        if is_done.all():
            break
```

With persistence enabled:
- `envs.reset()` skips actual reset and returns current state
- Training continues from where the previous training step left off
- Each training step runs up to `env.max_steps` additional steps
- Environment only resets when explicitly needed (e.g., WIN state in ARC-AGI)

### 1.3 Memory Clearing on Level Pass

In `ARCEnvironmentManager.step()` (lines 211-223), memory is cleared when the score increases (level passed):

```python
# Clear history for environments that passed a level (score increased)
for i in range(len(info_list)):
    score_before = scores_before[i]
    score_after = info_list[i]['score']
    if score_after > score_before:
        memory_len_before = len(self.memory[i])
        self.memory.clear_single_env(i)
        logger.warning(
            f"[MEMORY_CLEAR] Env {i} passed level: score {score_before} -> {score_after}"
        )
```

### 1.4 Configuration for Persistence

In `verl/trainer/main_ppo.py` (lines 158-166):

```python
# Initialize synchronizer if enabled
if config.env.get('enable_sync', False):
    if not config.env.get('enable_persistence', False):
        raise ValueError("enable_sync=True requires enable_persistence=True")
    
    from agent_system.environments.synchronizer import EnvironmentSynchronizer
    num_train_envs = config.data.train_batch_size * config.env.rollout.n
    synchronizer = EnvironmentSynchronizer(num_envs=num_train_envs, config=config)
    envs.synchronizer = synchronizer
```

Config parameters:
- `env.enable_persistence`: Enable persistence mode
- `env.max_steps`: Steps per training rollout (with persistence, env persists across rollouts)
- `env.val_max_steps`: Steps for validation rollout (no persistence, must complete in single rollout)
- `env.enable_sync`: Enable synchronization between environments (requires persistence)
- `env.sync_frequency`: How often to synchronize
- `env.sync_score_gap`: Score difference threshold for triggering sync

**Important**: `max_steps` and `val_max_steps` are separate because:
- Training with persistence: `max_steps=5` means 5 steps per training step, but env persists across steps
- Validation without persistence: `val_max_steps=15` means 15 steps total per episode (no persistence)

**AlfWorld**: The same persistence and episode-length tracking mechanism has been added to AlfWorld (training only; validation always resets). A per-env step counter persists across training steps and resets only on actual reset.

---

## Step 2: Understanding Webshop Training and Rewards

### 2.1 Webshop Environment (`agent_system/environments/env_package/webshop/envs.py`)

#### WebshopWorker.step() (lines 40-55)

```python
def step(self, action):
    obs, reward, done, info = self.env.step(action)
    info = dict(info or {})
    info['available_actions'] = self.env.get_available_actions()
    info['task_score'] = reward  # Original task score (0.0 to 1.0)

    # Redefine reward. We only use rule-based reward - win for 10, lose for 0.
    if done and reward == 1.0:
        info['won'] = True
        reward = 10.0
    else:
        info['won'] = False
        reward = 0

    return obs, reward, done, info
```

#### Reward Structure

**Current Implementation:**
- Reward is BINARY: 0 or 10
- `reward = 10.0` only when `done=True AND original_reward=1.0` (perfect completion)
- `reward = 0` otherwise (including partial completions)
- The original task score (0.0 to 1.0) is preserved in `info['task_score']` but not used for RL

**Answer to Step 2 Question: Is the reward only 0 or 1?**

Not exactly 0 or 1, but 0 or 10. The reward is binary:
- 10: Perfect completion (done=True, task_score=1.0)
- 0: Any other state (in progress, partial completion, failure)

The underlying `WebAgentTextEnv` returns a continuous task_score in [0, 1], but the verl-agent wrapper binarizes it.

### 2.2 Webshop Environment Manager (`agent_system/environments/env_manager.py`)

The `WebshopEnvironmentManager` class (lines 391-523):

```python
class WebshopEnvironmentManager(EnvironmentManagerBase):
    def reset(self, kwargs) -> Dict[str, Any]:
        obs, infos = self.envs.reset()  # Always full reset
        self.tasks = self.extract_task(obs)
        self.memory.reset(batch_size=len(infos))  # Always clear memory
        return observations, infos
    
    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)
        next_obs, rewards, dones, infos = self.envs.step(actions)
        self.memory.store({'text_obs': self.pre_text_obs, 'action': actions})
        ...
```

Key differences from ARC-AGI:
1. No persistence support (`reset()` always fully resets)
2. No skip_reset parameter
3. Memory always cleared on reset
4. No synchronization support

### 2.3 Original Behavior (Without Persistence)

To understand what persistence changes, here's the current training flow:

**Per Training Step:**
1. `vanilla_multi_turn_loop()` calls `envs.reset()`
2. `WebshopEnvironmentManager.reset()` calls `self.envs.reset()`
3. `WebshopMultiProcessEnv.reset()` selects new random goals, calls `worker.reset(idx)`
4. Each `WebshopWorker.reset(idx)` calls `env.reset(session=idx)` - NEW GOAL
5. Memory is cleared: `self.memory.reset(batch_size=...)`

**Per Step Within Training Step:**
1. Agent generates action
2. `WebshopEnvironmentManager.step()` calls `self.envs.step(actions)`
3. `WebshopWorker.step()` calls `env.step(action)`
4. If `done=True` in underlying env, it AUTO-RESETS (new random goal)
5. Observation returned is from NEW goal (not the completed one)

**Issue with Current Behavior:**
- Even within a single training step, if `done=True`, the env resets
- Next action in same rollout operates on a DIFFERENT goal
- This is inconsistent and wasteful

**With Persistence:**
- Remove auto-reset in `step()`
- Only reset on explicit `envs.reset()` at start of training step
- If `skip_reset=True`, continue from previous state
- Reset only environments that completed successfully

### 2.4 WebshopMultiProcessEnv.reset() (lines 175-192)

```python
def reset(self):
    idx = self._rng.choice(self.goal_idxs, size=self.env_num, replace=False)
    idx = np.repeat(idx, self.group_n).tolist()

    # Send reset commands to all workers
    futures = []
    for worker, i in zip(self._workers, idx):
        future = worker.reset.remote(i)
        futures.append(future)
```

Key observation: Webshop selects a random goal on each reset. With persistence, we need to preserve the current goal.

---

## Step 3: Proposed Modifications for Webshop Persistence

### 3.1 Design Goals

Apply the ARC-AGI persistence pattern to Webshop:
1. Each environment runs for `env.max_steps` steps per training iteration
2. Environment only resets when reward=10 (successful completion)
3. On non-completion, continue from current state in next training step
4. Preserve memory (action history) across training steps until completion

### 3.2 Key Differences from ARC-AGI Persistence

| Aspect | ARC-AGI | Webshop (Proposed) |
|--------|---------|-------------------|
| Reset Condition | Manual RESET action or WIN | reward == 10 (completion) |
| Level Progression | Score increases (0-8) | Binary (incomplete/complete) |
| Memory Clear | On score increase | On completion (reward=10) |
| Goal Preservation | Single game per session | Must preserve task on skip_reset |

### 3.3 Files to Modify

#### 3.3.1 `webshop/web_agent_site/envs/web_agent_text_env.py` (CRITICAL)

**Remove auto-reset in step():**

The most important change is removing the auto-reset behavior in `WebAgentTextEnv.step()`:

```python
def step(self, action):
    """
    Takes an action, updates WebShop environment, and returns (observation, reward, done, info)
    """
    info = None
    self.get_available_actions()

    # ... existing action handling ...

    # Update observation, state with the new action
    ob = self.observation
    text_list = [ob]
    self.prev_actions.append(action)
    # ... history handling ...
    state = ' [SEP] '.join(text_list[::-1])
    self.prev_obs.append(ob)
    
    # REMOVE THIS AUTO-RESET:
    # if status['done']:
    #     self.reset()
    
    return state, status['reward'], status['done'], info
```

**Why this is necessary:**
- Without this change, done=True triggers immediate reset with random goal
- The observation returned would be from a NEW environment
- Persistence requires keeping the current state after completion

#### 3.3.2 `agent_system/environments/env_package/webshop/envs.py`

**WebshopWorker class:**

Add persistence state tracking:

```python
class WebshopWorker:
    def __init__(self, seed, env_kwargs):
        # ... existing init ...
        self.persistence_enabled = env_kwargs.pop('persistence_enabled', False)
        self.first_reset_done = False
        self.current_session_idx = None  # Track current goal
        self.completed = False  # Track if current goal was completed successfully
    
    def step(self, action):
        """Execute a step in the environment"""
        obs, reward, done, info = self.env.step(action)
        info = dict(info or {})
        info['available_actions'] = self.env.get_available_actions()
        info['task_score'] = reward

        # Redefine reward. We only use rule-based reward - win for 10, lose for 0.
        if done and reward == 1.0:
            info['won'] = True
            reward = 10.0
            self.completed = True  # Mark for reset on next training step
        else:
            info['won'] = False
            reward = 0

        return obs, reward, done, info
    
    def reset(self, idx, skip_reset=False):
        # Persistence path: skip reset if enabled, initialized, and NOT completed
        if skip_reset and self.first_reset_done and self.persistence_enabled:
            if self.completed:
                # Environment completed successfully, do actual reset with new goal
                self.completed = False
                # Fall through to normal reset
            else:
                # Continue from current state
                obs = self.env.observation  # Use property access
                info = {
                    'available_actions': self.env.get_available_actions(),
                    'won': False
                }
                return obs, info
        
        # Normal reset path
        obs, info = self.env.reset(session=idx)
        self.current_session_idx = idx
        self.first_reset_done = True
        self.completed = False
        info = dict(info or {})
        info['available_actions'] = self.env.get_available_actions()
        info['won'] = False
        return obs, info
```

**WebshopMultiProcessEnv class:**

Add skip_reset support:

```python
def reset(self, skip_reset=False):
    if skip_reset:
        # For persistence: workers decide individually whether to reset
        # based on their completion status
        futures = []
        for worker in self._workers:
            future = worker.reset.remote(None, skip_reset=True)
            futures.append(future)
    else:
        # Original behavior: random goal selection
        idx = self._rng.choice(self.goal_idxs, size=self.env_num, replace=False)
        idx = np.repeat(idx, self.group_n).tolist()
        futures = []
        for worker, i in zip(self._workers, idx):
            future = worker.reset.remote(i, skip_reset=False)
            futures.append(future)
    
    results = ray.get(futures)
    ...
```

**Note:** Single-environment methods (`reset_single_env`, `step_single_env`) are NOT needed since we are skipping synchronization for Webshop.

#### 3.3.2 `agent_system/environments/env_manager.py`

**WebshopEnvironmentManager class:**

Add persistence support similar to ARCEnvironmentManager:

```python
class WebshopEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)
        
        # Persistence support (NEW)
        self.persistence_enabled = self.config.env.get('enable_persistence', False)
        self.first_reset_done = False
        
        # Track which environments completed (need actual reset)
        self.completed_mask = None
        
        # Synchronization support (NEW)
        self.synchronizer = None
        self.previous_info_list = []
        self.current_training_step = 0
    
    def reset(self, kwargs) -> Dict[str, Any]:
        # Determine if we should skip reset
        skip_reset = self.persistence_enabled and self.first_reset_done
        
        if skip_reset:
            # Reset only completed environments
            # Non-completed environments continue from current state
            obs, infos = self._selective_reset()
        else:
            obs, infos = self.envs.reset()
        
        # Only reset memory if NOT persisting
        if not skip_reset:
            self.memory.reset(batch_size=len(infos))
        
        # ... rest of reset logic ...
        self.first_reset_done = True
        return observations, infos
    
    def _selective_reset(self):
        """Reset only environments that completed successfully."""
        # For environments with completed_mask=True, do full reset (new goal)
        # For others, return current state
        ...
    
    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)
        next_obs, rewards, dones, infos = self.envs.step(actions)
        
        # Store memory
        self.memory.store({'text_obs': self.pre_text_obs, 'action': actions})
        
        # Track completions for selective reset (NEW)
        if self.persistence_enabled:
            for i, info in enumerate(infos):
                if info['won']:  # Successful completion
                    self.completed_mask[i] = True
                    # Clear memory for this environment
                    self.memory.clear_single_env(i)
        
        # ... rest of step logic ...
```

#### 3.3.3 `agent_system/environments/env_manager.py` - `make_envs()`

Add persistence config for Webshop:

```python
elif "webshop" in config.env.env_name.lower():
    from agent_system.environments.env_package.webshop import build_webshop_envs, webshop_projection
    
    env_kwargs = {
        'observation_mode': 'text', 
        'num_products': None,
        'human_goals': config.env.webshop.human_goals,
        'file_path': file_path,
        'attr_path': attr_path
    }
    
    # Add persistence support (NEW)
    if 'enable_persistence' in config.env:
        env_kwargs['persistence_enabled'] = config.env.enable_persistence
    
    _envs = build_webshop_envs(...)
```

---

## Step 4: Investigated Details and Answers

Based on code review of `webshop/web_agent_site/envs/web_agent_text_env.py`:

### 4.1 Observation Access (RESOLVED)

**Question:** Does `WebAgentTextEnv` expose a way to get current observation without calling `step()` or `reset()`?

**Answer: YES!** The `WebAgentTextEnv` class has an `observation` property (lines 194-209):

```python
@property
def observation(self):
    """Compiles state into either the `html` or `text` observation mode"""
    html = self.state['html']
    if self.observation_mode == 'html':
        return html
    elif self.observation_mode == 'text':
        return self.convert_html_to_text(html, simple=True)
    elif self.observation_mode == 'text_rich':
        return self.convert_html_to_text(html, simple=False)
    elif self.observation_mode == 'url':
        return self.state['url']
```

The `state` property (lines 211-221) provides access to browser state:

```python
@property
def state(self):
    return dict(
        url=self.browser.current_url,
        html=self.browser.page_source,
        instruction_text=self.instruction_text,
    )
```

**Implementation:** We can use `env.observation` directly. Optionally cache in `WebshopWorker` for safety.

### 4.2 Done State Handling - CRITICAL ISSUE (RESOLVED)

**Question:** What happens when we call `step()` on a Webshop environment that is already `done=True`?

**Answer: AUTO-RESET!** Looking at `step()` lines 136-138:

```python
if status['done']:
    self.reset()  # <-- AUTOMATIC RESET WHEN DONE!
return state, status['reward'], status['done'], info
```

**Critical Behavior:**
1. When `done=True` (user clicked "Buy Now"), the environment automatically calls `self.reset()`
2. This auto-reset generates a NEW random session (new goal)
3. The observation returned is already from the NEW environment
4. This happens INSIDE `step()`, before returning

**This is a major issue for persistence because:**
- We cannot prevent the auto-reset without modifying `WebAgentTextEnv.step()`
- After a purchase, the returned observation is already from a different goal
- The session/goal information is lost

**Original Behavior (without Persistence):**
- User takes action -> `step()` returns (obs, reward, done, info)
- If `done=True`, the env has ALREADY reset internally
- Next training step calls `envs.reset()` which creates another new session
- Result: TWO resets happen (one in step, one in rollout reset)

**Proposed Solutions:**

Option A: Modify `WebAgentTextEnv.step()` to NOT auto-reset:
```python
# In WebAgentTextEnv.step()
def step(self, action):
    ...
    # Remove the auto-reset:
    # if status['done']:
    #     self.reset()  # REMOVE THIS
    return state, status['reward'], status['done'], info
```

Option B: Cache state BEFORE auto-reset happens (less clean):
```python
# In WebshopWorker.step()
def step(self, action):
    # The underlying env will auto-reset if done
    obs, reward, done, info = self.env.step(action)
    
    if done and reward == 1.0:
        # Mark for explicit reset in next training step
        self.needs_explicit_reset = True
```

**Recommendation:** Option A - Modify `WebAgentTextEnv.step()` to remove auto-reset. This is cleaner and gives us full control.

### 4.3 Goal Preservation (RESOLVED)

**Question:** When `skip_reset=True`, how do we ensure the same shopping goal is preserved?

**Answer:** The `reset()` method (lines 253-273) behavior depends on `session` parameter:

```python
def reset(self, session=None, instruction_text=None):
    if session is not None:
        self.session = str(session)
        if isinstance(session, int):
            session_int = session
    else:
        # RANDOM new session if no session provided
        self.session = ''.join(random.choices(string.ascii_lowercase, k=10))
```

**Key insight:** The auto-reset in `step()` calls `self.reset()` WITHOUT session parameter, generating a random session.

**For Persistence:**
- When `skip_reset=True`, do NOT call `env.reset()` at all
- The browser state (`self.browser.page_source`, `self.browser.current_url`) persists
- Access current state via `env.observation` property

**Implementation:**
```python
# In WebshopWorker.reset()
def reset(self, idx, skip_reset=False):
    if skip_reset and self.first_reset_done and self.persistence_enabled:
        # Return current state without reset
        obs = self.env.observation
        info = {
            'available_actions': self.env.get_available_actions(),
            'won': False
        }
        return obs, info
    
    # Normal reset
    obs, info = self.env.reset(session=idx)
    self.current_session_idx = idx
    self.first_reset_done = True
    ...
```

### 4.4 Memory Clearing Trigger - Difference Explained (RESOLVED)

**Question:** What's the difference between `reward == 10` and `done == True`?

**Answer:** They are NOT equivalent! From `WebshopWorker.step()`:

```python
def step(self, action):
    obs, reward, done, info = self.env.step(action)
    info['task_score'] = reward  # Original: 0.0 to 1.0

    if done and reward == 1.0:
        info['won'] = True
        reward = 10.0
    else:
        info['won'] = False
        reward = 0
```

**Breakdown:**

| Scenario | done | Original task_score | Wrapper reward | won |
|----------|------|---------------------|----------------|-----|
| Still shopping | False | N/A | 0 | False |
| Bought wrong item | True | 0.0 - 0.99 | 0 | False |
| Perfect purchase | True | 1.0 | 10 | True |

**Key Distinction:**
- `done=True` means the user clicked "Buy Now" (purchased ANY item)
- `reward=10` (and `won=True`) means PERFECT match (correct item with correct options)
- You can be `done=True` with `reward=0` if you bought the wrong thing

**For Memory Clearing:**

Two options:

1. **Clear on `done=True`** (any completion):
   - Pros: Simpler, always start fresh for new goal
   - Cons: Lose history even on wrong purchase

2. **Clear on `won=True` / `reward=10`** (perfect completion only):
   - Pros: Matches ARC-AGI semantics ("level passed")
   - Cons: History accumulates on failures

**Recommendation:** Clear on `won=True` (reward=10) to match ARC-AGI pattern where memory clears only on successful level progression.

### 4.5 Synchronization Utility (RESOLVED - SKIP)

**Question:** Is synchronization needed for Webshop?

**Answer: NO, skip synchronization initially.**

Reasons:
1. **Different goals per environment:** Unlike ARC-AGI where all envs play the same game, Webshop envs have different shopping goals
2. **No partial progress:** ARC-AGI has score 0-8 (levels). Webshop is binary (bought or not)
3. **State not transferable:** Syncing browser state between different goals is meaningless

**Recommendation:** Do not implement synchronization for Webshop. Focus on basic persistence first.

---

## Step 5: Implementation Checklist

### Phase 1: Core Changes (Required) - COMPLETED

- [x] **CRITICAL:** Remove auto-reset in `WebAgentTextEnv.step()` (line 137)
- [x] Add `persistence_enabled` flag to `WebshopWorker.__init__()`
- [x] Add `completed` flag to track when done=True in `WebshopWorker`
- [x] Implement `skip_reset` logic in `WebshopWorker.reset()` using `env.observation` property
- [x] Add `skip_reset` parameter to `WebshopMultiProcessEnv.reset()`
- [x] Add persistence attributes to `WebshopEnvironmentManager`
- [x] Implement selective reset logic: reset only `completed=True` environments
- [x] Add memory clearing when `done=True` (episode complete)
- [x] Update `make_envs()` to pass `persistence_enabled` config

### Phase 2: Testing

- [x] Example script created: `examples/baseline/webshop_group1_rein_step5.sh` with persistence enabled
- [ ] Test that environments persist across training steps
- [ ] Verify memory is preserved until completion
- [ ] Confirm completed environments get new goals on next reset
- [ ] Check observation consistency after skip_reset
- [ ] Verify `env.observation` returns correct state without step()

### Phase 3: Optional Enhancements (Skip for Now)

- [ ] ~~Add synchronization support~~ (Not applicable for Webshop)
- [ ] Consider intermediate reward signals if learning is slow
- [ ] Add metrics for tracking persistence effectiveness
- [ ] Add wandb logging for completion rates across training steps

---

## Summary

### What We Learned

1. **Observation Access:** `WebAgentTextEnv` has an `observation` property - no caching needed
2. **Auto-Reset Issue:** `step()` auto-resets on `done=True` - MUST be removed for persistence
3. **Goal Preservation:** Skip calling `reset()` entirely to keep current browser state
4. **Reward vs Done:** `done=True` != `reward=10`. Clear memory only on `won=True`
5. **Synchronization:** Not applicable for Webshop due to different goals per environment

### Key Differences from ARC-AGI

| Aspect | ARC-AGI | Webshop |
|--------|---------|---------|
| Reset Trigger | Score increase (level pass) | `won=True` (perfect purchase) |
| Auto-Reset | No | YES - must be removed |
| Observation Access | Via render() | Via `observation` property |
| Synchronization | Useful (same game) | Not applicable (different goals) |
| Goal Preservation | Single game | Must track `session_idx` |

### Files to Modify (Priority Order)

1. `webshop/web_agent_site/envs/web_agent_text_env.py` - Remove auto-reset (CRITICAL)
2. `agent_system/environments/env_package/webshop/envs.py` - Add persistence to workers
3. `agent_system/environments/env_manager.py` - Add `WebshopEnvironmentManager` persistence
4. `agent_system/environments/env_manager.py` (`make_envs`) - Pass config

### Design Decisions (Confirmed)

1. **Partial Completion Handling:** Reset on `done=True` regardless of `won` status.
   - Reason: "Buy Now" is terminal - the goal cannot be completed anymore after clicking it.
   - Implementation: Mark environment as `completed=True` when `done=True`, reset on next training step.

2. **Max Steps per Goal:** Not needed.
   - The agent will naturally complete or fail goals within reasonable time.
   - No artificial timeout required.

