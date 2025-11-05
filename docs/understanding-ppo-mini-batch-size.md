# Understanding PPO Mini Batch Size

## Quick Answer

`ppo_mini_batch_size` controls how the collected trajectory data is divided during PPO training updates. It's **NOT** about data collection, it's about **gradient updates**.

## PPO Training Flow

### Step 1: Rollout (Data Collection)
```
Collect trajectories from environments:
- 16 environments × 1 repetition × 10 steps = 160 samples

Result: Full batch of 160 samples with:
- input_ids, attention_mask, responses
- rewards, advantages, returns
- old_log_probs (from rollout policy)
```

### Step 2: Training Update (Uses ppo_mini_batch_size)
```
Full batch (160 samples) is divided into mini-batches for training:
- ppo_mini_batch_size = 32
- Number of mini-batches = 160 / 32 = 5 mini-batches

For each PPO epoch:
  For each mini-batch (32 samples):
    - Forward pass through actor model
    - Compute policy loss (PPO objective)
    - Backward pass
    - Update gradients
```

## Why Use Mini Batches?

### 1. Memory Efficiency
- Full batch (160 samples) may not fit in GPU memory
- Mini-batches (32 samples) fit comfortably
- Process data in chunks rather than all at once

### 2. Gradient Stability
- Smaller batches provide more gradient updates
- More frequent updates = better training stability
- Standard PPO practice from the original paper

### 3. Computational Efficiency
- Can parallelize across GPUs more efficiently
- Balance between throughput and convergence

## The Divisibility Requirement

### Why Must Batch Size Be Divisible by ppo_mini_batch_size?

The code in `adjust_batch` (utils.py) ensures:
```python
size_divisor = LCM(size_divisor_ref, size_divisor_rollout, size_divisor_actor)
```

Where:
- `size_divisor_actor = ppo_mini_batch_size`
- `size_divisor_ref = log_prob_micro_batch_size_per_gpu × n_gpus`
- `size_divisor_rollout = log_prob_micro_batch_size_per_gpu × n_gpus`

All components need data divisible by their batch size for efficient parallel processing.

### What Happens If Not Divisible?

**Your Error**:
```
Batch size: 16 samples (8 envs × 1 group × 2 steps)
ppo_mini_batch_size: 64
LCM: 64

16 % 64 = 16 (remainder)
Need to add: 64 - 16 = 48 samples
Cannot sample 48 from 16! → ERROR
```

## Configuration Rules

### Rule 1: Total Samples ≥ ppo_mini_batch_size
```
Total samples = train_data_size × group_size × max_steps
Total samples should be ≥ ppo_mini_batch_size
```

### Rule 2: Total Samples Should Be Divisible by ppo_mini_batch_size
```
(train_data_size × group_size × max_steps) % ppo_mini_batch_size == 0
```

If not divisible, the system will duplicate samples (padding) which wastes computation.

### Rule 3: Consider LCM with Other Batch Sizes
```
size_divisor = LCM(
    ppo_mini_batch_size,
    log_prob_micro_batch_size_per_gpu × n_gpus,  # Usually 1 × 8 = 8
    log_prob_micro_batch_size_per_gpu × n_gpus   # Usually 1 × 8 = 8
)
```

## Examples

### Example 1: Your Configuration (step10_vc33_7b_16u.sh)
```
train_data_size = 16
group_size = 1
max_steps = 10
Total samples = 16 × 1 × 10 = 160

ppo_mini_batch_size = 32
log_prob_micro_batch_size_per_gpu = 1
n_gpus = 8

size_divisor = LCM(32, 8, 8) = 32
160 % 32 = 0 ✓ (perfect fit!)

Mini-batches per epoch: 160 / 32 = 5 mini-batches
```

### Example 2: Original Configuration (comp_step30_vc33_7b_8u_50s_baseline.sh)
```
train_data_size = 8
group_size = 8
max_steps = 50
Total samples = 8 × 8 × 50 = 3200

ppo_mini_batch_size = 64
size_divisor = LCM(64, 8, 8) = 64
3200 % 64 = 0 ✓

Mini-batches per epoch: 3200 / 64 = 50 mini-batches
```

### Example 3: What Went Wrong Initially
```
train_data_size = 8
group_size = 1
max_steps = 2
Total samples = 8 × 1 × 2 = 16

ppo_mini_batch_size = 64 (copied from baseline)
size_divisor = LCM(64, 8, 8) = 64
16 % 64 = 16 ✗ (not divisible!)

System tries to pad 16 → 64 by duplicating 48 samples
But only have 16 samples available → ERROR
```

## How to Choose ppo_mini_batch_size

### Option 1: Make It Divide Total Samples Evenly
```
Total samples = 160
Good choices: 8, 16, 32, 40, 80, 160
Bad choices: 64, 128 (not divisors of 160)
```

### Option 2: Use Powers of 2
```
Common values: 8, 16, 32, 64, 128, 256
Benefits: Efficient for GPU computation
```

### Option 3: Balance Update Frequency
```
Larger mini-batch (64, 128):
- Fewer gradient updates per epoch
- More stable gradients
- Lower training variance

Smaller mini-batch (8, 16):
- More gradient updates per epoch
- Potentially faster convergence
- Higher training variance
```

## Relationship with Other Parameters

```
Full Batch Size (160 samples)
    ↓ [Split into mini-batches]
Mini Batch (32 samples) ← ppo_mini_batch_size controls this
    ↓ [Distributed across GPUs]
Micro Batch Per GPU (32/8 = 4 samples) ← ppo_micro_batch_size_per_gpu controls this
```

### The Hierarchy:
1. **Full Batch**: All collected rollout data (160 samples)
2. **Mini Batch**: Chunk for one gradient update (32 samples)
3. **Micro Batch**: Data processed by one GPU (4 samples per GPU with 8 GPUs)

## Your Configuration Analysis

```bash
train_data_size=16
group_size=1
max_steps=10
ppo_mini_batch_size=32
```

**Calculations**:
- Total samples: 16 × 1 × 10 = 160
- Mini-batches: 160 / 32 = 5
- Micro-batches per GPU: 32 / 8 = 4 samples per GPU

**PPO Training Loop**:
```
For each epoch (default ppo_epochs=1):
  Mini-batch 1 (samples 0-31):   forward + backward + update
  Mini-batch 2 (samples 32-63):  forward + backward + update
  Mini-batch 3 (samples 64-95):  forward + backward + update
  Mini-batch 4 (samples 96-127): forward + backward + update
  Mini-batch 5 (samples 128-159): forward + backward + update
```

**Result**: 5 gradient updates per training step

## Key Takeaways

1. **ppo_mini_batch_size** controls how many samples are processed in each gradient update
2. Must be ≤ total collected samples
3. Should divide total samples evenly to avoid padding/duplication
4. Typical values: 16-256 depending on total data and GPU memory
5. For your setup with 160 samples, `ppo_mini_batch_size=32` is a good choice (gives 5 updates)

## Quick Reference Table

| Config | Total Samples | ppo_mini_batch_size | Mini-Batches | Updates Per Step |
|--------|---------------|---------------------|--------------|------------------|
| 8 envs × 1 × 2 steps | 16 | 16 | 1 | 1 |
| 8 envs × 1 × 5 steps | 40 | 8 | 5 | 5 |
| 16 envs × 1 × 10 steps | 160 | 32 | 5 | 5 |
| 8 envs × 8 × 50 steps | 3200 | 64 | 50 | 50 |

