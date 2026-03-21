## Detailed Explanation of Environment Step Returns

### 1. **Understanding `obs`, `reward`, `dones`, and `info`**

When calling `next_obs, rewards, dones, infos = envs.step(text_actions)`, these four values represent:

#### **`obs` (Observations)**
The observation is what the agent perceives from the environment after taking an action. In the Sokoban context:

```python
# From SokobanEnvironmentManager.step()
if self.is_multi_modal:
    next_obs = np.array(next_obs, next_obs[0].dtype)  # RGB image array
    next_observations = {
        'text': self.build_text_obs(infos),      # Text description with prompt
        'image': next_obs,                        # Visual observation (RGB)
        'anchor': next_obs                        # Anchor state for GiGPO grouping
    }
else:
    next_observations = {
        'text': self.build_text_obs(infos, next_obs),  # ASCII grid representation
        'image': None,
        'anchor': next_obs                              # Raw state for grouping
    }
```

- **Text observation**: Formatted prompt containing game state, rules, and history
- **Image observation**: RGB array representation of the game board (if `mode='rgb_array'`)
- **Anchor observation**: Raw state used for GiGPO's step-level advantage computation

#### **`reward` (Reward Signal)**
The reward indicates how good the action was:

```python
# From SokobanWorker.step()
obs, reward, done, info = self.env.step(action)

# In SokobanEnvironmentManager.step()
rewards = to_numpy(rewards)  # Convert to numpy array
```

- In Sokoban, typically:
  - +1.0 for winning (all boxes on targets)
  - -0.1 for each step (step penalty)
  - 0.0 for invalid moves
  - Intermediate rewards may be given for placing boxes on targets

#### **`dones` (Episode Termination Flags)**
Boolean array indicating whether each environment episode has ended:

```python
dones = to_numpy(dones)  # Shape: (num_envs,)
```

- `True` when:
  - The puzzle is solved (all boxes on targets)
  - Maximum steps reached (`config.env.max_steps`)
  - The game enters an unwinnable state
- `False` otherwise

#### **`info` (Additional Information Dictionary)**
Contains auxiliary information not part of the MDP but useful for logging/debugging:

```python
# Example info structure in Sokoban
info = {
    'won': True/False,              # Whether the puzzle was solved
    'is_action_valid': True/False,  # Whether the action was valid
    'data_source': 'sokoban',       # Environment identifier
    # Additional environment-specific metrics
}
```

### 2. **Adding a New Environment - Complete Guide**

To add a new environment to the system, follow these three main steps:

#### **Step 1: Create Environment Package**

Create a new directory under `agent_system/environments/env_package/your_env/`:

```python
# your_env/envs.py
import ray
import gym
import numpy as np

class YourEnvWorker:
    """Ray remote actor for individual environment instance"""
    def __init__(self, mode, env_kwargs):
        self.env = YourGymEnv(mode, **env_kwargs)
    
    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return obs, reward, done, info
    
    def reset(self, seed_for_reset):
        obs, info = self.env.reset(seed=seed_for_reset)
        return obs, info
    
    def render(self, mode_for_render):
        return self.env.render(mode=mode_for_render)

class YourMultiProcessEnv(gym.Env):
    """Ray-based parallel environment wrapper"""
    def __init__(self, seed=0, env_num=1, group_n=1, mode='rgb_array',
                 resources_per_worker={"num_cpus": 0.1}, is_train=True, env_kwargs=None):
        super().__init__()
        
        if not ray.is_initialized():
            ray.init()
        
        self.is_train = is_train
        self.group_n = group_n
        self.env_num = env_num
        self.num_processes = env_num * group_n
        
        # Create Ray actors
        env_worker = ray.remote(**resources_per_worker)(YourEnvWorker)
        self.workers = []
        for i in range(self.num_processes):
            worker = env_worker.remote(mode, env_kwargs)
            self.workers.append(worker)
    
    def step(self, actions):
        # Parallel execution
        futures = [worker.step.remote(action) 
                  for worker, action in zip(self.workers, actions)]
        results = ray.get(futures)
        
        obs_list, reward_list, done_list, info_list = [], [], [], []
        for obs, reward, done, info in results:
            obs_list.append(obs)
            reward_list.append(reward)
            done_list.append(done)
            info_list.append(info)
        
        return obs_list, reward_list, done_list, info_list
    
    def reset(self):
        # Generate seeds with grouping
        if self.is_train:
            seeds = np.random.randint(0, 2**16 - 1, size=self.env_num)
        else:
            seeds = np.random.randint(2**16, 2**32 - 1, size=self.env_num)
        seeds = np.repeat(seeds, self.group_n).tolist()
        
        # Parallel reset
        futures = [worker.reset.remote(seed) 
                  for worker, seed in zip(self.workers, seeds)]
        results = ray.get(futures)
        
        obs_list = [obs for obs, _ in results]
        info_list = [info for _, info in results]
        return obs_list, info_list

def build_your_envs(seed=0, env_num=1, group_n=1, mode='rgb_array', 
                   resources_per_worker={"num_cpus": 0.1}, is_train=True, env_kwargs=None):
    return YourMultiProcessEnv(seed, env_num, group_n, mode, 
                              resources_per_worker, is_train, env_kwargs)
```

Also create a projection function to map text actions to environment actions:

```python
# your_env/__init__.py
def your_env_projection(text_actions):
    """Convert text actions to environment-specific format"""
    actions = []
    valids = []
    
    for text_action in text_actions:
        # Parse text action (e.g., "move north", "pick up key")
        action, is_valid = parse_action(text_action)
        actions.append(action)
        valids.append(is_valid)
    
    return actions, valids
```

#### **Step 2: Define Prompts**

Create `agent_system/environments/prompts/your_env.py`:

```python
YOUR_ENV_TEMPLATE = """
You are an expert agent operating in the {env_name} environment.

# Your Goal
{goal_description}

# Rules
{rules}

# Current Step
Your current observation is:
{current_observation}
Your admissible actions are {admissible_actions}.

Now it's your turn to make a move (choose ONE action only for the current step).
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, choose an admissible action and present it within <action> </action> tags.
"""

YOUR_ENV_TEMPLATE_WITH_HISTORY = """
You are an expert agent operating in the {env_name} environment.

# Your Goal
{goal_description}

# Rules
{rules}

# History
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and actions:
{action_history}

# Current Step
You are now at step {current_step} and your current observation is:
{current_observation}
Your admissible actions are {admissible_actions}.

Now it's your turn to make a move (choose ONE action only for the current step).
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, choose an admissible action and present it within <action> </action> tags.
"""
```

#### **Step 3: Register in Environment Manager**

Create a custom environment manager in `env_manager.py`:

```python
class YourEnvEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()  # For history tracking
        super().__init__(envs, projection_f, config)
    
    def reset(self, kwargs):
        obs, infos = self.envs.reset()
        self.memory.reset(batch_size=len(obs))
        
        # Build observations dictionary
        observations = {
            'text': self.build_text_obs(obs, init=True),
            'image': obs if self.is_visual else None,
            'anchor': obs  # For GiGPO grouping
        }
        return observations, infos
    
    def step(self, text_actions: List[str]):
        # Project text actions to env actions
        actions, valids = self.projection_f(text_actions)
        
        # Environment step
        next_obs, rewards, dones, infos = self.envs.step(actions)
        
        # Store history
        self.memory.store({
            'obs': self.current_obs,
            'action': actions
        })
        
        # Add validity information
        for i, info in enumerate(infos):
            info['is_action_valid'] = to_numpy(valids[i])
        
        # Build next observations
        next_observations = {
            'text': self.build_text_obs(next_obs),
            'image': next_obs if self.is_visual else None,
            'anchor': next_obs
        }
        
        return next_observations, to_numpy(rewards), to_numpy(dones), infos
    
    def build_text_obs(self, obs: List[Any], init: bool = False) -> List[str]:
        """Convert raw observations to text prompts"""
        text_obs = []
        
        for i in range(len(obs)):
            if init or self.config.env.history_length <= 0:
                prompt = YOUR_ENV_TEMPLATE.format(
                    env_name=self.config.env.env_name,
                    goal_description=self.get_goal_description(i),
                    rules=self.get_rules(),
                    current_observation=self.format_observation(obs[i]),
                    admissible_actions=self.get_admissible_actions(i)
                )
            else:
                # Include history
                history, valid_len = self.memory.fetch(
                    self.config.env.history_length,
                    obs_key="obs",
                    action_key="action"
                )
                prompt = YOUR_ENV_TEMPLATE_WITH_HISTORY.format(
                    env_name=self.config.env.env_name,
                    goal_description=self.get_goal_description(i),
                    rules=self.get_rules(),
                    step_count=len(self.memory[i]),
                    history_length=valid_len[i],
                    action_history=history[i],
                    current_step=len(self.memory[i]) + 1,
                    current_observation=self.format_observation(obs[i]),
                    admissible_actions=self.get_admissible_actions(i)
                )
            
            text_obs.append(prompt)
        
        return text_obs
    
    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        """Process batch for success metrics"""
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info.get('won', 0))
                success['success_rate'].append(won_value)
                # Add environment-specific metrics
                return
```

Finally, register in the `make_envs` function:

```python
# In env_manager.py, make_envs() function
elif "your_env" in config.env.env_name.lower():
    from agent_system.environments.env_package.your_env import (
        build_your_envs, your_env_projection
    )
    
    env_kwargs = {
        # Your environment-specific parameters
        'param1': config.env.your_env.param1,
        'param2': config.env.your_env.param2,
    }
    
    _envs = build_your_envs(
        seed=config.env.seed,
        env_num=config.data.train_batch_size,
        group_n=group_n,
        is_train=True,
        env_kwargs=env_kwargs,
        resources_per_worker=resources_per_worker
    )
    _val_envs = build_your_envs(
        seed=config.env.seed + 1000,
        env_num=config.data.val_batch_size,
        group_n=1,
        is_train=False,
        env_kwargs=env_kwargs,
        resources_per_worker=resources_per_worker
    )
    
    projection_f = partial(your_env_projection)
    envs = YourEnvEnvironmentManager(_envs, projection_f, config)
    val_envs = YourEnvEnvironmentManager(_val_envs, projection_f, config)
    return envs, val_envs
```

### Key Design Principles

1. **Parallel Execution**: Use Ray actors for efficient multi-environment execution
2. **Grouping Support**: Enable `group_n` for algorithms like GRPO/GiGPO that need multiple rollouts from the same initial state
3. **Observation Structure**: Always provide text, image (if applicable), and anchor observations
4. **History Management**: Use memory systems to maintain action-observation history
5. **Prompt Engineering**: Create clear, structured prompts that guide the model's reasoning
6. **Metrics Tracking**: Implement `_process_batch` to collect environment-specific success metrics