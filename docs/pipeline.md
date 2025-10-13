I'll help you understand the training process after running the `run_sokoban.sh` script. Let me explore the codebase to trace through the entire training flow.

[9 tools called]

Based on my analysis of the codebase, I'll explain the complete training process after running the `run_sokoban.sh` script, covering how training is performed, environment interaction, reward computation, and backpropagation using the Gigpo algorithm.

## Training Process Overview

### 1. **Initialization Phase**

After running `run_sokoban.sh`, the system initializes the following components:

```python
# From main_ppo.py - TaskRunner.run()
# 1. Initialize environments
envs, val_envs = make_envs(config)

# 2. Initialize tokenizer and processor
tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
processor = hf_processor(local_path, trust_remote_code=trust_remote_code)

# 3. Initialize TrajectoryCollector for multi-turn environment interaction
traj_collector = TrajectoryCollector(config=config, tokenizer=tokenizer, processor=processor)

# 4. Initialize reward managers
reward_fn = EpisodeRewardManager(tokenizer=tokenizer, num_examine=0, normalize_by_length=False)
val_reward_fn = EpisodeRewardManager(tokenizer=tokenizer, num_examine=1, normalize_by_length=False)

# 5. Initialize RayPPOTrainer
trainer = RayPPOTrainer(config=config, tokenizer=tokenizer, ...)
trainer.init_workers()
trainer.fit()
```

### 2. **Main Training Loop**

The training happens in `RayPPOTrainer.fit()` method:

```python
# From ray_trainer.py - fit() method
for epoch in range(self.config.trainer.total_epochs):
    for batch_dict in self.train_dataloader:
        # Convert to DataProto format
        batch: DataProto = DataProto.from_single_dict(batch_dict)
```

### 3. **Environment Interaction (Multi-Turn Loop)**

The environment interaction is the core of the agent-environment loop:

```python
# From ray_trainer.py - within fit() method
# Agent-environment loop through TrajectoryCollector
gen_batch_output = self.traj_collector.multi_turn_loop(
    gen_batch=gen_batch,
    actor_rollout_wg=self.actor_rollout_wg,
    envs=self.envs,
    is_train=True,
)
```

The `vanilla_multi_turn_loop` in `TrajectoryCollector` manages the interaction:

```python
# From rollout_loop.py - vanilla_multi_turn_loop()
# 1. Reset environments
obs, infos = envs.reset(kwargs=gen_batch.non_tensor_batch.pop('env_kwargs', None))

# 2. Trajectory collection loop
for _step in range(self.config.env.max_steps):
    # a. Preprocess observations (text/image) into model input format
    batch = self.preprocess_batch(gen_batch=gen_batch, obs=obs)
    
    # b. Generate action using the policy model
    batch_output_padded = actor_rollout_wg.generate_sequences(batch_input_padded)
    
    # c. Decode model outputs to text actions
    text_actions = self.tokenizer.batch_decode(batch.batch['responses'], skip_special_tokens=True)
    
    # d. Step in environment
    next_obs, rewards, dones, infos = envs.step(text_actions)
    
    # e. Accumulate rewards and episode information
    episode_rewards[active_masks] += torch_to_numpy(rewards)[active_masks]
    episode_lengths[active_masks] += 1
    
    # f. Check termination
    if is_done.all():
        break
```

### 4. **Reward Computation**

Rewards are computed at multiple levels:

```python
# From ray_trainer.py - After environment rollout
# 1. Compute step-level discounted returns for GiGPO
if self.config.algorithm.adv_estimator == AdvantageEstimator.GiGPO:
    step_rewards_tensor = core_gigpo.compute_step_discounted_returns(
        batch=batch,
        gamma=self.config.algorithm.gamma
    )
    batch.batch['step_rewards'] = step_rewards_tensor

# 2. Compute token-level rewards using the reward manager
reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)
batch.batch["token_level_scores"] = reward_tensor
```

The `EpisodeRewardManager` handles episode-level rewards:

```python
# From episode.py - EpisodeRewardManager.__call__()
# Extract episode rewards from environment interaction
episode_rewards = data_item.non_tensor_batch['episode_rewards']
episode_lengths = data_item.non_tensor_batch['episode_lengths']
```

### 5. **GiGPO Advantage Computation**

The Gigpo algorithm computes advantages using both episode-level and step-level information:

```python
# From ray_trainer.py - compute_advantage()
elif adv_estimator == AdvantageEstimator.GiGPO:
    advantages, returns = core_gigpo.compute_gigpo_outcome_advantage(
        token_level_rewards=data.batch['token_level_rewards'],  # Episode rewards
        step_rewards=data.batch['step_rewards'],               # Step-level rewards
        response_mask=data.batch['response_mask'],
        anchor_obs=data.non_tensor_batch['anchor_obs'],        # State anchors
        index=data.non_tensor_batch['uid'],                    # Episode grouping
        traj_index=data.non_tensor_batch['traj_uid'],
        step_advantage_w=step_advantage_w,                      # Weight for step advantages
        mode=gigpo_mode,                                        # "mean_norm" or "mean_std_norm"
        enable_similarity=gigpo_enable_similarity,
        similarity_thresh=gigpo_similarity_thresh,
    )
```

The GiGPO advantage computation involves:

```python
# From core_gigpo.py - compute_gigpo_outcome_advantage()
# 1. Compute episode relative advantages (Eq. 3 in paper)
episode_advantages = episode_norm_reward(token_level_rewards, response_mask, index, traj_index, epsilon, remove_std)

# 2. Anchor state grouping (Eq. 6 in paper)
step_group_uids = build_step_group(anchor_obs, index, enable_similarity, similarity_thresh)

# 3. Compute step relative advantages (Eq. 7 in paper)
step_advantages = step_norm_reward(step_rewards, response_mask, step_group_uids, epsilon, remove_std)

# 4. Compute joint advantages (Eq. 8 in paper)
scores = episode_advantages + step_advantage_w * step_advantages
```

### 6. **PPO Policy Update**

The policy is updated using the computed advantages:

```python
# From ray_trainer.py - PPO update section
# 1. Compute old log probabilities
old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
batch = batch.union(old_log_prob)

# 2. Compute reference log probabilities (if using KL penalty)
if self.use_reference_policy:
    ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
    batch = batch.union(ref_log_prob)

# 3. Update actor policy
actor_output = self.actor_rollout_wg.update_actor(batch)
```

### 7. **Backpropagation and Loss Computation**

The actor update involves PPO loss computation:

```python
# From dp_actor.py - update_policy()
def update_policy(self, data: DataProto):
    self.actor_module.train()
    
    # PPO epochs
    for epoch in range(self.config.ppo_epochs):
        for minibatch in dataloader:
            # Compute log probabilities for current policy
            new_log_probs = self.compute_log_prob(minibatch)
            
            # Compute PPO loss components:
            # - Policy gradient loss with clipped ratio
            # - KL divergence loss (if enabled)
            # - Entropy bonus
            # - Invalid action penalty (if enabled)
            
            # Backpropagate
            loss.backward()
            self.actor_optimizer.step()
```

### 8. **Complete Training Flow Summary**

1. **Data Loading**: Load prompts from the dataset
2. **Environment Reset**: Initialize Sokoban environments with task descriptions
3. **Multi-Turn Rollout**:
   - Model generates action text based on visual observation
   - Environment executes action and returns new observation
   - Collect trajectory data (states, actions, rewards)
4. **Reward Computation**:
   - Episode-level rewards from environment
   - Step-level discounted returns
5. **GiGPO Advantage Estimation**:
   - Episode relative advantages (comparing within same initial state)
   - Step relative advantages (comparing across similar anchor states)
   - Combined advantages with weighting
6. **PPO Update**:
   - Compute policy ratio (new_prob/old_prob)
   - Clip ratio for stable updates
   - Add KL penalty and entropy bonus
   - Backpropagate loss
7. **Validation**: Periodic evaluation on validation set
8. **Checkpointing**: Save model weights periodically

The key innovation of GiGPO is its two-level advantage computation that considers both episode-level performance (full trajectory) and step-level performance (comparing actions at similar states), which provides more informative learning signals for multi-step reasoning tasks like Sokoban.