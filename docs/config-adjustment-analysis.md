# Configuration Adjustment Analysis

## Comparing alfworld vs ARC Configurations

### alfworld Configuration (run_alfworld.sh)
```bash
train_data_size=16
group_size=8
max_steps=50
ppo_mini_batch_size=128
ppo_micro_batch_size_per_gpu=16
log_prob_micro_batch_size_per_gpu=16

Total samples = 16 × 8 × 50 = 6400
Mini-batches = 6400 / 128 = 50
LCM = LCM(128, 16×8, 16×8) = LCM(128, 128, 128) = 128
```

### Target: 16 envs, group_size=1

**Option A: Maintain Similar Total Samples**
```bash
train_data_size=16
group_size=1
max_steps=400  # To get 6400 samples
Total = 16 × 1 × 400 = 6400
```
❌ Too many steps (unrealistic for ARC)

**Option B: Reasonable Step Count (20 steps)**
```bash
train_data_size=16
group_size=1
max_steps=20
Total = 16 × 1 × 20 = 320 samples
```
✓ More reasonable for ARC environment

## Parameter Adjustments Needed

### 1. ppo_mini_batch_size

**alfworld**: 128 (for 6400 samples)
**ARC with 320 samples**: Need to reduce

**Calculation**:
```
Total samples = 320
Good options (divisors of 320): 8, 16, 20, 32, 40, 64, 80, 160, 320

Recommended: 32 or 64
- 32: gives 320/32 = 10 mini-batches (more updates)
- 64: gives 320/64 = 5 mini-batches (fewer, larger updates)

Choice: 64 (matches the pattern from step20_vc33_7b_8u.sh which uses 16 for 160 samples)
Scaling: 160 samples → 16, so 320 samples → 32 or 64
```

### 2. ppo_micro_batch_size_per_gpu

**alfworld**: 16 (text-only, smaller sequences)
**ARC**: 1 (vision model, much larger sequences due to image tokens)

**Reason**: Vision models with Qwen2.5-VL have very long sequences due to image patches. Must keep at 1.

### 3. log_prob_micro_batch_size_per_gpu

**alfworld**: 16
**ARC**: 1

**Reason**: Same as above - vision sequences are much longer.

## Final Configuration for 16 envs, group_size=1, 20 steps

```bash
train_data_size=16
group_size=1
max_steps=20
ppo_mini_batch_size=64  # or 32
ppo_micro_batch_size_per_gpu=1  # Must be 1 for vision
log_prob_micro_batch_size_per_gpu=1  # Must be 1 for vision

Total samples = 16 × 1 × 20 = 320
LCM = LCM(64, 1×8, 1×8) = LCM(64, 8, 8) = 64
320 % 64 = 0 ✓
```

## Key Differences: Text vs Vision Models

| Parameter | Text (alfworld) | Vision (ARC) | Reason |
|-----------|----------------|--------------|---------|
| ppo_micro_batch_size_per_gpu | 16 | 1 | Vision tokens are much longer |
| log_prob_micro_batch_size_per_gpu | 16 | 1 | Vision tokens are much longer |
| max_prompt_length | 2048 | 10000 | Vision needs more tokens for image |
| max_response_length | 512 | 1024 | ARC needs longer responses |
| freeze_vision_tower | N/A | true | Don't fine-tune vision encoder |

## Scaling Rules

### When Increasing train_data_size:

**From 8 → 16 (2x increase)**:
1. Keep group_size the same (or adjust based on algorithm needs)
2. Keep max_steps the same (or adjust based on task complexity)
3. Scale ppo_mini_batch_size proportionally:
   - If total samples doubles, consider doubling ppo_mini_batch_size
   - Or keep it the same for more gradient updates

### When Changing group_size:

**From 8 → 1 (GRPO to PPO)**:
1. May need to increase train_data_size to maintain parallelism
2. Disable filter_groups (set enable=False)
3. Adjust ppo_mini_batch_size based on new total samples

## Recommendation for step20_vc33_7b_8u.sh

Current:
```bash
train_data_size=8, group_size=1, max_steps=20
Total = 160, ppo_mini_batch_size=16
```

Update to 16 envs:
```bash
train_data_size=16, group_size=1, max_steps=20
Total = 320, ppo_mini_batch_size=64
```

OR keep fewer samples but more updates:
```bash
train_data_size=16, group_size=1, max_steps=10
Total = 160, ppo_mini_batch_size=32
```

