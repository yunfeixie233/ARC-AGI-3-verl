# ARC History Implementation Analysis

## Question 1: Can SimpleMemory Store Images?

### Answer: NO - SimpleMemory is designed for TEXT only

**Evidence from `agent_system/memory/memory.py` (lines 88-95):**

```python
for j, rec in enumerate(recent):
    step_num = start_idx + j + 1
    act = rec[action_key]
    obs = rec[obs_key]
    lines.append(
        f"[Observation {step_num}: '{obs}', Action {step_num}: '{act}']"
    )
```

The `fetch()` method converts everything to strings using f-strings. This means:
- If you store `{'image': np.array(...), 'grid': [...]}`, it will be converted to string like `"{'image': array(...), 'grid': [...]}"` 
- This is NOT useful for the LLM

### What ALL Environments Store:

| Environment | What's Stored in Memory | Format |
|-------------|------------------------|--------|
| **SearchEnvironment** | `actions` (strings), `next_obs` (strings) | TEXT |
| **AlfWorldEnvironment** | `text_obs` (strings), `actions` (strings) | TEXT |
| **SokobanEnvironment** | `text_obs` (rendered string OR tiny_rgb_array string), `actions` (text like "Up", "Down") | TEXT |
| **WebshopEnvironment** | `text_obs` (strings), `actions` (strings) | TEXT |
| **AppWorldEnvironment** | `text_obs` (strings), `actions` (strings) | TEXT |

### Sokoban's Multimodal Strategy (CRITICAL INSIGHT):

Even though Sokoban displays **images** to the LLM via `<image>` tags:

1. **What it stores in memory:** `tiny_rgb_array` - a TEXT string representation of the grid
   ```python
   # Line 268 in env_manager.py
   self.pre_text_obs = self.envs.render(mode='tiny_rgb_array')  # Returns a STRING!
   ```

2. **What tiny_rgb_array is:** (from `sokoban/env.py` line 124-126)
   ```python
   if mode == 'tiny_rgb_array':
       lookup = lambda cell: self.GRID_LOOKUP.get(cell, "?")
       return "\n".join("".join(lookup(cell) for cell in row) for row in room_state)
   # Returns something like:
   # "###\n#P#\n###"
   ```

3. **When using images:** Sokoban uses `SOKOBAN_VISUAL_TEMPLATE` which has **NO history** - it's completely static!
   ```python
   # Line 334 in env_manager.py
   if self.is_multi_modal:
       obs = SOKOBAN_VISUAL_TEMPLATE  # No history variables!
   ```

### Recommendation for ARC:

**Option A: Follow Sokoban's Pattern (RECOMMENDED)**
- Store TEXT descriptions of observations (not raw images)
- When history_length > 0, include history in TEXT prompt
- The current image `<image>` shows the latest state
- History provides context about previous actions and their outcomes

**Option B: Create New Memory Class**
- Only if you want to store actual images for future display
- Would need a custom `fetch()` method that returns structured data instead of formatted text
- More complex and not aligned with existing patterns

### What Current ARC Implementation Should Do:

```python
# In arc_env_manager.py - CURRENT IMPLEMENTATION (CORRECT):
self.memory.store({
    'text_obs': self.pre_text_obs,  # TEXT observation from previous step
    'action': text_actions  # TEXT actions like "<answer>(4, 32)</answer>"
})
```

This follows the pattern of ALL other environments!

---

## Question 2: What Method in Sokoban Takes History as Input?

### Answer: `build_text_obs()` method

**From `env_manager.py` lines 314-345:**

```python
def build_text_obs(self, infos, text_obs: List[str]=None, init: bool = False):
    """This function builds the text observation for the agent."""
    
    # Step 1: Fetch history if not initial and history enabled
    if not init and self.config.env.history_length > 0:
        memory_contexts, valid_lens = self.memory.fetch(
            self.config.env.history_length,
            obs_key="text_obs",
            action_key="action"
        )
    
    # Step 2: Build prompts for each environment
    for i in range(len(infos)):
        if init or self.config.env.history_length <= 0:
            # No history
            obs = SOKOBAN_TEMPLATE_NO_HIS.format(
                current_observation=text_obs[i],
            )
        else:
            # With history
            obs = SOKOBAN_TEMPLATE.format(
                step_count=len(self.memory[i]),
                history_length=valid_lens[i],
                action_history=memory_contexts[i],  # <-- HISTORY INSERTED HERE
                current_step=len(self.memory[i]) + 1,
                current_observation=text_obs[i],
            )
```

### How History is Inserted:

The history is **inserted directly into the prompt template** as `{action_history}`.

**From `prompts/sokoban.py` line 68:**
```python
SOKOBAN_TEMPLATE = """
...
# Current Step
Prior to this step, you have already taken {step_count} step(s). 
Below are the most recent {history_length} observations and the corresponding actions you took: 
{action_history}    # <--- HISTORY GOES HERE

You are now at step {current_step} and your current observation is:
{current_observation}
...
"""
```

### What `action_history` Contains:

From `SimpleMemory.fetch()` output (lines 88-95 in `memory.py`):
```python
lines.append(
    f"[Observation {step_num}: '{obs}', Action {step_num}: '{act}']"
)
memory_contexts.append("\n".join(lines))
```

Example output:
```
[Observation 1: '###\n#P#\n###', Action 1: 'right']
[Observation 2: '###\n_P#\n###', Action 2: 'up']
[Observation 3: '###\nPP#\n###', Action 3: 'left']
```

---

## Question 3: Cross-Reference with Other Environments

### Summary of History Handling Across All Environments:

| Environment | Stores | Fetches | Inserts Into Template? |
|-------------|--------|---------|----------------------|
| **Search** | strings | obs_key="information", action_key="search" | YES - SEARCH_TEMPLATE has {memory_context} |
| **AlfWorld** | text_obs, actions | obs_key="text_obs", action_key="action" | YES - ALFWORLD_TEMPLATE has {action_history} |
| **Sokoban (text)** | text_obs, actions | obs_key="text_obs", action_key="action" | YES - SOKOBAN_TEMPLATE has {action_history} |
| **Sokoban (visual)** | tiny_rgb_array (string), actions | NOT FETCHED | NO - SOKOBAN_VISUAL_TEMPLATE is static |
| **Webshop** | text_obs, actions | obs_key="text_obs", action_key="action" | YES - WEBSHOP_TEMPLATE has {action_history} |
| **AppWorld** | text_obs, actions | Manual iteration in build_text_obs | YES - APPWORLD_TEMPLATE has {action_history} |
| **GymCards** | NO MEMORY | N/A | NO - No history support |

### Common Pattern (Used by 5/7 environments):

```python
# 1. In __init__:
self.memory = SimpleMemory()
self.pre_text_obs = []  # Store previous TEXT observations

# 2. In reset():
self.memory.reset(batch_size=len(obs))
self.pre_text_obs = text_observations

# 3. In step():
self.memory.store({
    'text_obs': self.pre_text_obs,  # Previous TEXT observations
    'action': text_actions  # TEXT actions (not integers)
})
self.pre_text_obs = next_text_observations  # Update for next step

# 4. In build_text_obs():
if not init and self.config.env.history_length > 0:
    memory_contexts, valid_lens = self.memory.fetch(
        self.config.env.history_length,
        obs_key="text_obs",
        action_key="action"
    )
    
    # Then insert into template:
    prompt = TEMPLATE.format(
        ...,
        action_history=memory_contexts[i],
        ...
    )
```

---

## Final Implementation for ARC

### Current ARC Implementation (CORRECT - Already Follows Best Practices):

```python
# arc_env_manager.py

class ARCEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()  # ✓ Uses SimpleMemory
        super().__init__(envs, projection_f, config)
        self.pre_text_obs = []  # ✓ Stores TEXT observations
    
    def reset(self, kwargs):
        self.memory.reset(batch_size=len(obs_list))
        observations = self._format_observations(obs_list, info_list, init=True)
        self.pre_text_obs = observations['text']  # ✓ Store TEXT
        return observations, info_list
    
    def step(self, text_actions: List[str]):
        # ✓ Store TEXT observations and TEXT actions (following Sokoban pattern)
        self.memory.store({
            'text_obs': self.pre_text_obs,
            'action': text_actions
        })
        
        next_observations = self._format_observations(next_obs_list, info_list)
        self.pre_text_obs = next_observations['text']  # ✓ Update for next iteration
        return next_observations, rewards, dones, info_list
    
    def build_text_obs(self, obs_list, info_list, init=False):
        # ✓ Fetch history if needed
        if not init and self.config.env.history_length > 0:
            memory_contexts, valid_lens = self.memory.fetch(
                self.config.env.history_length,
                obs_key="text_obs",
                action_key="action"
            )
        
        for i, (obs, info) in enumerate(zip(obs_list, info_list)):
            if init or self.config.env.history_length <= 0:
                # No history
                template = get_arc_template(template_name, with_history=False)
                prompt = template.format(
                    component_context=component_context,
                    score=score
                )
            else:
                # ✓ With history - insert into template
                template = get_arc_template(template_name, with_history=True)
                prompt = template.format(
                    component_context=component_context,
                    score=score,
                    action_history=memory_contexts[i],  # ✓ History inserted here
                    step_count=len(self.memory[i]),
                    current_step=len(self.memory[i]) + 1,
                    history_length=valid_lens[i]
                )
```

### What Happens with Images:

1. **Image Display:** The `<image>` tag in the prompt shows the CURRENT state (most recent observation)
2. **History in Text:** Previous actions and their outcomes are described in TEXT in the `{action_history}` section
3. **No Image History:** Past images are NOT stored or displayed (following Sokoban's multimodal pattern)
4. **Text-Only Summaries:** For history, we store concise text summaries (score, state, component count) instead of full prompts with `<image>` tags

### Implementation Detail:

The `_build_text_only_obs()` method creates concise summaries for history:

```python
def _build_text_only_obs(self, obs_list, info_list):
    """Build text-only observations for history storage (no <image> tags)."""
    text_only_obs = []
    for obs, info in zip(obs_list, info_list):
        grid_array = self._grid_to_array(obs['grid'])
        _, components = self.frame_processor.segment_frame(grid_array)
        score = info.get('score', 0)
        state = info.get('state', 'UNKNOWN')
        
        # Create concise summary without <image> tags
        summary = f"Score: {score}, State: {state}, Components: {len(components)} interactive objects detected"
        text_only_obs.append(summary)
    return text_only_obs
```

This avoids the multimodal processing error where multiple `<image>` tags would require multiple image tensors.

### Example Prompt with History:

```
# HISTORY
Prior to this step, you have already taken 2 step(s). 
Below are the most recent 2 actions you took:
[Observation 1: 'Score: 0, State: PLAYING, Components: 5 interactive objects detected', Action 1: '<answer>(10, 20)</answer>']
[Observation 2: 'Score: 1, State: PLAYING, Components: 4 interactive objects detected', Action 2: '<answer>(15, 25)</answer>']

# CURRENT STEP
You are now at step 3.

# CURRENT GRID:
<image>    <-- Shows CURRENT state only (the only actual image)

# GAME STATE
Current score: 2

# INTERACTIVE COMPONENTS
Component 1 (Interactive): Position (12, 15), Color: red
Component 2 (Interactive): Position (20, 30), Color: blue
...
```

---

## Wandb Logging and History

### Question: Will Wandb Log the History Info?

**YES** - Looking at `rollout_loop.py` line 376:

```python
def _prepare_nested_trajectories(...):
    for step_idx, step_dict in enumerate(trajectory_steps):
        # Decode text action and prompt
        action_text = self.tokenizer.decode(step_dict['responses'], skip_special_tokens=True)
        prompt_text = self.tokenizer.decode(step_dict['input_ids'], skip_special_tokens=True)  # <-- Full prompt
        
        step_data.append([
            str(traj_uid[traj_idx]),
            global_step,
            step_idx,
            prompt_text,  # <-- This WILL include history if present
            action_text,
            float(step_reward),
            ...
        ])
```

**What gets logged:**
- `prompt_text` contains the FULL prompt including:
  - The `# HISTORY` section with past observations/actions
  - The `<image>` tag
  - All other template content

So yes, when you look at wandb trajectory logs, you'll see the complete prompt with history information for each step!

---

## Configuration

To enable history, set in your config YAML:

```yaml
env:
  history_length: 3  # Keep last 3 steps in history (0 = disabled)
```

