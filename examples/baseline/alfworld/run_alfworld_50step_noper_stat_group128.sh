export LD_LIBRARY_PATH=/ephemeral/games-workspace/conda/envs/verl-agent-webshop/lib/python3.10/site-packages/nvidia/nvjitlink/lib:$LD_LIBRARY_PATH

set -x
if [ ! -f .env ]; then
    echo "Error: .env file not found!"
    exit 1
fi

set -a
source .env
set +a
ENGINE=${1:-vllm}
SCRIPT_NAME=$(basename "$0" .sh)
PROJECT_NAME="verl_agent_alfworld"
CKPT_DIR="./checkpoints/${PROJECT_NAME}"

EXISTING_CKPT=$(ls -td ${CKPT_DIR}/${SCRIPT_NAME}_* 2>/dev/null | head -1)
if [ -n "$EXISTING_CKPT" ]; then
    EXP_NAME=$(basename "$EXISTING_CKPT")
    echo "Resuming from existing checkpoint: $EXISTING_CKPT"
else
    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    EXP_NAME="${SCRIPT_NAME}_${TIMESTAMP}"
    echo "Starting new experiment: $EXP_NAME"
fi

LOG_DIR="./logs"
mkdir -p $LOG_DIR
LOG_FILE="${LOG_DIR}/${EXP_NAME}.log"
exec > >(tee -a "$LOG_FILE") 2>&1
echo "Logging to: $LOG_FILE"

# Configuration: 2 tasks x 64 environments (large GRPO group comparison)
#
# Setup comparison:
#   Original (16x8):  train_data_size=16 * group_size=8  = 128 environments, 16 tasks
#   This (2x64):      train_data_size=2  * group_size=64 = 128 environments, 2 tasks
#
# Note: train_data_size must be divisible by n_gpus (2), so minimum is 2.
#
# GRPO behavior:
#   - 64 trajectories compared in each of 2 groups
#   - Strong advantage signal: mean/std computed over 64 samples per group
#   - Each group of 64 envs shares the same seed and gamefile
#
# Trade-offs:
#   - HIGH exploration within each task (64 different action sequences)
#   - LOW task diversity per step (only 2 tasks per training step)
#   - Model sees all tasks over epochs, but slower coverage

num_cpus_per_env_worker=0.1

# 2 tasks x 64 environments (train_data_size must be divisible by n_gpus=2)
train_data_size=2
val_data_size=128
group_size=64

# We only use data preparation to indicate the modality and the data size.
python3 -m examples.data_preprocess.prepare \
    --mode 'text' \
    --train_data_size $train_data_size \
    --val_data_size $val_data_size

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=./data/text/train.parquet \
    data.val_files=./data/text/test.parquet \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=2048 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=checkpoint/Qwen2.5-1.5B-Instruct \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False \
    env.env_name=alfworld/AlfredTWEnv \
    env.seed=0 \
    env.max_steps=50 \
    env.rollout.n=$group_size \
    env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name='verl_agent_alfworld' \
    trainer.experiment_name=$EXP_NAME \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.max_actor_ckpt_to_keep=2 \
    trainer.max_critic_ckpt_to_keep=2 \
    trainer.test_freq=5 \
    trainer.total_epochs=600 \
    trainer.val_before_train=True $@

