# verl-agent Training Flow with Webshop Environment

This document explains how verl-agent is trained within the Webshop environment, with a focus on how multiple parallel environments are managed and how group rewards are computed for algorithms like GRPO and GiGPO.

---

## 1. Overview of the Training Architecture

The verl-agent training system consists of several key components:

1. **RayPPOTrainer** (`verl/trainer/ppo/ray_trainer.py`): The main training loop
2. **TrajectoryCollector** (`agent_system/multi_turn_rollout/rollout_loop.py`): Collects multi-turn trajectories from environments
3. **WebshopMultiProcessEnv** (`agent_system/environments/env_package/webshop/envs.py`): Vectorized environment wrapper
4. **Advantage Computation** (`verl/trainer/ppo/core_algos.py`, `gigpo/core_gigpo.py`): GRPO/GiGPO algorithms

---

## 2. Environment Configuration

### 2.1 Key Parameters

```
env_num       : Number of unique tasks (prompts/goals)
group_n       : Number of rollouts per task (for group-based algorithms)
num_processes : env_num * group_n (total parallel environments)
max_steps     : Maximum steps per training rollout (with persistence, env can span rollouts)
val_max_steps : Maximum steps per validation episode (no persistence)
```

### 2.2 Environment Grouping

When using GRPO or GiGPO, environments are grouped by the same task:

```python
# In WebshopMultiProcessEnv.__init__():
self.num_processes = env_num * group_n

# In reset():
idx = self._rng.choice(self.goal_idxs, size=self.env_num, replace=False)
idx = np.repeat(idx, self.group_n).tolist()  # Repeat each goal group_n times
```

For example, with `env_num=4` and `group_n=8`:
- 4 unique shopping tasks are selected
- Each task is assigned to 8 parallel environments (32 total)
- Environments [0-7] share task 0, [8-15] share task 1, etc.

---

## 3. Reward Structure in Webshop

### 3.1 Sparse Binary Rewards

Webshop uses a rule-based, sparse reward signal:

```python
# In WebshopWorker.step():
if done and reward == 1.0:
    info['won'] = True
    reward = 10.0  # Win: reward = 10
else:
    info['won'] = False
    reward = 0     # Lose or intermediate: reward = 0
```

This means:
- **Intermediate steps**: reward = 0
- **Episode end (success)**: reward = 10
- **Episode end (failure)**: reward = 0

---

## 4. Trajectory Collection Process

### 4.1 Multi-Turn Rollout Loop

The `vanilla_multi_turn_loop` method collects trajectories:

```python
# Training: max_steps per rollout; Validation: val_max_steps per episode
max_steps = self.config.env.max_steps if is_train else self.config.env.val_max_steps
for _step in range(max_steps):
    # 1. Preprocess observations into model input format
    batch = self.preprocess_batch(gen_batch=gen_batch, obs=obs)
    
    # 2. Generate actions from the policy model
    batch_output = actor_rollout_wg.generate_sequences(batch_input)
    
    # 3. Decode text actions
    text_actions = tokenizer.batch_decode(batch.batch['responses'])
    
    # 4. Execute actions in all environments
    next_obs, rewards, dones, infos = envs.step(text_actions)
    
    # 5. Accumulate rewards and track episode lengths
    episode_rewards[active_masks] += rewards[active_masks]
    episode_lengths[active_masks] += 1
    
    # 6. Store step data for training
    for i in range(batch_size):
        total_batch_list[i].append(batch_list[i])
```

### 4.2 Data Structure

After trajectory collection, data is organized as:

```
total_batch_list: List[List[Dict]]
    - Outer list: one entry per environment (batch_size)
    - Inner list: one entry per step in the trajectory
    - Dict contains: input_ids, responses, rewards, active_masks, traj_uid, uid

episode_rewards: np.ndarray[batch_size]
    - Cumulative reward for each trajectory (sum of step rewards)

episode_lengths: np.ndarray[batch_size]
    - Number of steps taken in each trajectory
```

---

## 5. Group Reward Computation

### 5.1 Unique Identifiers (UIDs)

Two types of identifiers are used for grouping:

```python
# uid: Groups environments with the SAME TASK (shared across group_n environments)
if i % config.env.rollout.n == 0:
    uid = str(uuid.uuid4())
uid_batch.append(uid)

# traj_uid: Unique identifier for each TRAJECTORY
traj_uid = np.array([str(uuid.uuid4()) for _ in range(batch_size)])
```

| Environment | Task | uid | traj_uid |
|-------------|------|-----|----------|
| 0 | Task A | uid_A | traj_0 |
| 1 | Task A | uid_A | traj_1 |
| 2 | Task A | uid_A | traj_2 |
| 3 | Task A | uid_A | traj_3 |
| 4 | Task B | uid_B | traj_4 |
| 5 | Task B | uid_B | traj_5 |
| ... | ... | ... | ... |

---

## 6. GRPO Advantage Computation

### 6.1 Algorithm Overview

GRPO (Group Relative Policy Optimization) computes advantages by comparing episode rewards within a group of environments sharing the same task.

```python
# In compute_grpo_outcome_advantage():

# 1. Sum token-level rewards to get episode score
scores = token_level_rewards.sum(dim=-1)  # Shape: (batch_size,)

# 2. Group scores by uid (same task)
id2score = defaultdict(list)
for i in range(bsz):
    id2score[index[i]].append(scores[i])

# 3. Compute mean and std for each group
for idx in id2score:
    id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
    id2std[idx] = torch.std(torch.tensor(id2score[idx]))

# 4. Normalize scores within each group
for i in range(bsz):
    if norm_adv_by_std_in_grpo:
        scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
    else:
        scores[i] = scores[i] - id2mean[index[i]]
```

### 6.2 Concrete Example

Suppose we have 8 environments (group_n=8) for the same shopping task:

| Env | Episode Reward | Outcome |
|-----|---------------|---------|
| 0 | 10 | Won |
| 1 | 0 | Lost |
| 2 | 10 | Won |
| 3 | 0 | Lost |
| 4 | 0 | Lost |
| 5 | 10 | Won |
| 6 | 0 | Lost |
| 7 | 0 | Lost |

**GRPO Advantage Calculation:**

```
Mean = (10 + 0 + 10 + 0 + 0 + 10 + 0 + 0) / 8 = 3.75
Std  = sqrt(variance) = 4.84

Normalized advantages:
- Won (reward=10):  (10 - 3.75) / 4.84 = +1.29
- Lost (reward=0):  (0 - 3.75) / 4.84 = -0.77
```

This means:
- **Winning trajectories get positive advantage** (+1.29)
- **Losing trajectories get negative advantage** (-0.77)
- The policy is updated to increase probability of winning actions and decrease probability of losing actions

---

## 7. GiGPO Advantage Computation

### 7.1 Algorithm Overview

GiGPO (Group In-context Policy Optimization) extends GRPO with step-level grouping based on shared observations (anchor states).

```python
# In compute_gigpo_outcome_advantage():

# 1. Episode-level advantage (same as GRPO)
episode_advantages = episode_norm_reward(token_level_rewards, response_mask, index, traj_index)

# 2. Build step-level groups based on anchor observations
step_group_uids = build_step_group(anchor_obs, index, enable_similarity, similarity_thresh)

# 3. Step-level advantage (comparing steps with same observation)
step_advantages = step_norm_reward(step_rewards, response_mask, step_group_uids)

# 4. Combined advantage
scores = episode_advantages + step_advantage_w * step_advantages
```

### 7.2 Step-Level Grouping

Steps are grouped when they share the same observation (anchor state):

```python
# In build_step_group():
clusters = defaultdict(list)
for i, obs in enumerate(obs_group):
    clusters[to_hashable(obs)].append(indices[i])

# Each cluster gets a unique step_group_uid
for obs, original_indices in clusters.items():
    uid = str(uuid.uuid4())
    for original_idx in original_indices:
        step_group_uids[original_idx] = uid
```

### 7.3 Example Scenario

Consider 4 environments exploring the same product page:

| Env | Step | Observation | Action | Step Reward |
|-----|------|-------------|--------|-------------|
| 0 | 3 | "Product X details" | "click[Buy]" | 10 |
| 1 | 3 | "Product X details" | "click[Back]" | 0 |
| 2 | 3 | "Product X details" | "click[Buy]" | 10 |
| 3 | 3 | "Product X details" | "search[Y]" | 0 |

Since all 4 environments have the same observation at step 3, they form a **step group**.

**Step-Level Advantage:**

```
Mean = (10 + 0 + 10 + 0) / 4 = 5.0

Step advantages:
- "click[Buy]":  (10 - 5) = +5
- "click[Back]": (0 - 5) = -5
- "search[Y]":   (0 - 5) = -5
```

This provides more fine-grained credit assignment than episode-level rewards alone.

---

## 8. Training Loop Integration

### 8.1 Complete Flow

```python
# In RayPPOTrainer.fit():

for batch_dict in train_dataloader:
    # 1. Collect trajectories from environments
    gen_batch_output = traj_collector.multi_turn_loop(
        gen_batch=gen_batch,
        actor_rollout_wg=actor_rollout_wg,
        envs=envs,
        is_train=True,
        global_step=global_steps,
    )
    
    # 2. Compute step rewards for GiGPO
    if adv_estimator == AdvantageEstimator.GiGPO:
        step_rewards = compute_step_discounted_returns(batch, gamma)
        batch.batch['step_rewards'] = step_rewards
    
    # 3. Compute token-level rewards
    reward_tensor = reward_fn(batch)
    batch.batch['token_level_scores'] = reward_tensor
    
    # 4. Compute advantages using GRPO or GiGPO
    batch = compute_advantage(
        batch,
        adv_estimator=config.algorithm.adv_estimator,
        gamma=config.algorithm.gamma,
        step_advantage_w=config.algorithm.gigpo.step_advantage_w,
    )
    
    # 5. Update actor using PPO loss with computed advantages
    actor_output = actor_rollout_wg.update_actor(batch)
```

### 8.2 Key Configuration

```yaml
# Environment configuration
env:
  rollout:
    n: 8  # group_n: number of rollouts per task
  max_steps: 10       # steps per training rollout (persistence can span rollouts)
  val_max_steps: 15   # steps per validation episode (no persistence)

# Algorithm configuration  
algorithm:
  adv_estimator: gigpo  # or grpo
  gamma: 1.0
  gigpo:
    step_advantage_w: 1.0  # weight for step-level advantage
    mode: mean_std_norm    # normalization mode
```

---

## 9. Summary

### 9.1 Key Insights

1. **Environment Grouping**: Multiple environments (group_n) are assigned the same task to enable relative comparisons within the group.

2. **Sparse Rewards**: Webshop provides binary sparse rewards (10 for success, 0 otherwise), making group-based advantage estimation essential.

3. **GRPO**: Computes advantages by normalizing episode rewards within each task group. Trajectories that outperform the group average get positive advantages.

4. **GiGPO**: Extends GRPO with step-level grouping based on shared observations, providing finer-grained credit assignment for sequential decision-making.

5. **Advantage Normalization**: Both algorithms use mean (and optionally std) normalization to ensure stable training regardless of absolute reward magnitudes.

### 9.2 Why Group Rewards Matter

Without group-based advantage estimation:
- Sparse rewards provide weak learning signals
- No relative comparison to distinguish good from bad trajectories
- All winning trajectories treated equally regardless of difficulty

With group-based advantage estimation:
- Relative performance within same task provides richer gradients
- Winning in a difficult group contributes more to learning
- Step-level grouping (GiGPO) enables credit assignment to individual decisions
