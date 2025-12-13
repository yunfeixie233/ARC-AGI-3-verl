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
export VLLM_ATTENTION_BACKEND=XFORMERS

num_cpus_per_env_worker=0.1 # The CPU resource allocated for each environment worker. If you want to use less CPU resources, you can decrease this value.

# 32 parallel environments, 10 steps per rollout
# With group_size=1: 32 tasks x 1 repetition = 32 parallel environments
# Total samples = 32 x 1 x 10 = 320
train_data_size=128
val_data_size=128
group_size=1  # No grouping (standard PPO)
mode="mean_norm" # "mean_norm" or "mean_std_norm"

python3 -m examples.data_preprocess.prepare \
    --mode 'visual' \
    --train_data_size $train_data_size \
    --val_data_size $val_data_size


ray stop
pkill -u ubuntu ray
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=gigpo \
    data.train_files=./data/visual/train.parquet \
    data.val_files=./data/visual/test.parquet \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=20000 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.image_key=images \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=./checkpoint/Qwen2.5-32B-Instruct \
    actor_rollout_ref.model.use_shm=True \
    actor_rollout_ref.model.lora_rank=64 \
    actor_rollout_ref.model.lora_alpha=64 \
    actor_rollout_ref.actor.optim.lr=3e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.freeze_vision_tower=True \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=-1 \
    actor_rollout_ref.model.target_modules=all-linear \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.3 \
    actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.5 \
    +algorithm.max_rollout_retry_attempts=3 \
    +algorithm.drop_failed_rollouts=False \
    algorithm.filter_groups.enable=False \
    algorithm.use_kl_in_reward=False \
    algorithm.gamma=0.95 \
    algorithm.gigpo.step_advantage_w=1.0 \
    algorithm.gigpo.mode=$mode \
    env.env_name=arc-agi-3 \
    env.seed=0 \
    env.max_steps=5 \
    env.rollout.n=$group_size \
    +env.arc_mode='both' \
    +env.arc_text_only=true \
    +env.arc_prompt_template='ARC_AGI_BASIC_TEMPLATE' \
    +env.memory_store_mode='component' \
    +env.history_format='v1' \
    ++env.history_length=5 \
    ++env.history_type='valid' \
    +env.enable_persistence=true \
    +env.enable_no_passing_penalty=true \
    +env.enable_no_change_penalty=false \
    +env.no_passing_penalty_value=-0.1 \
    +env.enable_sync=true \
    +env.sync_score_gap=1 \
    +env.sync_strategy='random' \
    +env.sync_frequency=1 \
    env.game_id='vc33-6ae7bf49eea5' \
    env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name='verl_agent_arcagi' \
    trainer.experiment_name=$SCRIPT_NAME \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=500 \
    trainer.total_epochs=500 \
    trainer.val_before_train=False \
    trainer.rollout_data_dir=./rollout_logs \
    +algorithm.enable_no_change_retry=true \
    +algorithm.max_no_change_retry_attempts=3 \
    trainer.validation_data_dir=./validation_logs $@
