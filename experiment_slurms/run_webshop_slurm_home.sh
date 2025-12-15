#!/usr/bin/env -S stdbuf -oL -eL bash
#SBATCH --account=av_research
#SBATCH --partition=interactive,polar,grizzly,polar3,polar4,backfill_singlenode,batch_singlenode,backfill_block1
#SBATCH --gpus=2
#SBATCH --time=3:59:30
#SBATCH --nodes=1
#SBATCH --cpus-per-task=60
#SBATCH --mem=450G
#SBATCH --job-name=webshop
#SBATCH --output=experiment_slurms/sbatch_output/%j_webshop.out
#SBATCH --error=experiment_slurms/sbatch_output/%j_webshop.err
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
export CUDA_HOME="/usr/local/cuda"
set -euo pipefail
set -x
source /lustre/fs12/portfolios/av/projects/av_research/users/shiyil/yunfei/conda/bin/activate
conda activate verl-agent-webshop

BASE_PATH="/lustre/fs12/portfolios/av/projects/av_research/users/shiyil/yunfei/verl_agent"
CODE_PATH="$BASE_PATH"
cd "$CODE_PATH"

project_name=verl_agent_webshop
experiment_name=gigpo_webshop
export MODEL_PATH="$BASE_PATH/checkpoint/Qwen2.5-1.5B-Instruct"

EXPERIMENT_ROOT="$BASE_PATH/experiments/$project_name/$experiment_name"
mkdir -p "$EXPERIMENT_ROOT"/{logs,checkpoints,cache}

ENGINE=vllm
ulimit -u 65536
export VLLM_ATTENTION_BACKEND=XFORMERS

num_cpus_per_env_worker=0.1
train_data_size=16
val_data_size=128
group_size=8
mode="mean_norm"

MAX_PROMPT_LENGTH=4096
MAX_RESPONSE_LENGTH=512

DATA_PATH="$BASE_PATH/data/text"
train_path="$DATA_PATH/train.parquet"
test_path="$DATA_PATH/test.parquet"

export CUDA_DEVICE_MAX_CONNECTIONS=1
export TRITON_CACHE_DIR="$EXPERIMENT_ROOT/cache"
export TRITON_HOME="$EXPERIMENT_ROOT/cache"
export VLLM_CACHE_ROOT="$EXPERIMENT_ROOT/cache"
export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  pkill -9 -f "ray::.*${SLURM_JOB_ID}" 2>/dev/null || true
fi
ray stop --force 2>/dev/null || true
rm -rf /tmp/ray /tmp/ray_session_* 2>/dev/null || true
unset RAY_ADDRESS
export RAY_IGNORE_REINIT_ERROR=1

LOG_FILE="$EXPERIMENT_ROOT/logs/${experiment_name}.log"
SAVE_DIR="$EXPERIMENT_ROOT/checkpoints"

: "${USE_WANDB:=online}"
if [[ "$USE_WANDB" == "disabled" || "$USE_WANDB" == "off" ]]; then
  export WANDB_MODE="disabled"
  LOGGER_CONFIG='["console"]'
else
  export WANDB_API_KEY="${WANDB_API_KEY:-0ff1feaaaaf719c209f24fec37d878aee51b04fb}"
  export WANDB_PROJECT="${WANDB_PROJECT:-verl_agent_webshop}"
  export WANDB_CACHE_DIR="$EXPERIMENT_ROOT/cache"
  export WANDB_CONFIG_DIR="$EXPERIMENT_ROOT/cache"
  export WANDB_DATA_DIR="$EXPERIMENT_ROOT/cache"
  export WANDB_ARTIFACT_DIR="$EXPERIMENT_ROOT/cache"
  export WANDB_MODE="online"
  LOGGER_CONFIG='["console","wandb"]'
  export WANDB_RUN_ID="$experiment_name"
  export WANDB_RESUME="allow"
fi

log(){ echo "[$(date)] $*"; }

REQUEUE_NEEDED=0
SCRIPT_PATH="$(readlink -f -- "${BASH_SOURCE[0]:-$0}")"

on_usr1() {
  log "Got USR1: graceful stop requested."
  REQUEUE_NEEDED=1
  if [[ -n "${PY_PID:-}" ]]; then
    kill -TERM "$PY_PID" 2>/dev/null || true
  fi
}

on_term() {
  log "Got TERM (cancel); will NOT requeue."
  [[ -n "${PY_PID:-}" ]] && kill -TERM "$PY_PID" 2>/dev/null || true
  exit 143
}

trap on_usr1 USR1
trap on_term TERM

# Data preparation
python3 -m examples.data_preprocess.prepare \
    --mode 'text' \
    --train_data_size $train_data_size \
    --val_data_size $((val_data_size * 2))

ARGS=(
  algorithm.adv_estimator=gigpo
  data.train_files="$train_path"
  data.val_files="$test_path"
  data.train_batch_size="$train_data_size"
  data.val_batch_size="$val_data_size"
  data.max_prompt_length="$MAX_PROMPT_LENGTH"
  data.max_response_length="$MAX_RESPONSE_LENGTH"
  data.filter_overlong_prompts=True
  data.truncation='error'
  data.return_raw_chat=True

  actor_rollout_ref.model.path="$MODEL_PATH"
  actor_rollout_ref.actor.optim.lr=1e-6
  actor_rollout_ref.model.use_remove_padding=True
  actor_rollout_ref.actor.ppo_mini_batch_size=64
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8
  actor_rollout_ref.actor.use_kl_loss=True
  actor_rollout_ref.actor.kl_loss_coef=0.01
  actor_rollout_ref.actor.kl_loss_type=low_var_kl
  actor_rollout_ref.model.enable_gradient_checkpointing=True
  actor_rollout_ref.actor.fsdp_config.param_offload=False
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False

  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16
  actor_rollout_ref.rollout.tensor_model_parallel_size=2
  actor_rollout_ref.rollout.name="$ENGINE"
  actor_rollout_ref.rollout.gpu_memory_utilization=0.6
  actor_rollout_ref.rollout.enable_chunked_prefill=False
  actor_rollout_ref.rollout.enforce_eager=False
  actor_rollout_ref.rollout.free_cache_engine=False
  actor_rollout_ref.rollout.val_kwargs.temperature=0.4
  actor_rollout_ref.rollout.val_kwargs.do_sample=True

  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16
  actor_rollout_ref.ref.fsdp_config.param_offload=True

  actor_rollout_ref.actor.use_invalid_action_penalty=True
  actor_rollout_ref.actor.invalid_action_penalty_coef=0.1

  algorithm.use_kl_in_reward=False
  algorithm.gamma=0.95
  algorithm.gigpo.step_advantage_w=1.0
  algorithm.gigpo.mode="$mode"

  env.env_name=Webshop
  env.seed=0
  env.max_steps=15
  env.rollout.n="$group_size"
  env.resources_per_worker.num_cpus="$num_cpus_per_env_worker"

  trainer.critic_warmup=0
  trainer.logger="$LOGGER_CONFIG"
  trainer.project_name="$project_name"
  trainer.experiment_name="$experiment_name"
  trainer.n_gpus_per_node=2
  trainer.nnodes=1
  trainer.save_freq=-1
  trainer.test_freq=5
  trainer.total_epochs=150
  trainer.val_before_train=True

  +trainer.save_dir="$SAVE_DIR"
  trainer.default_local_dir="$SAVE_DIR"
  trainer.resume_mode=auto
)

python3 -u -m verl.trainer.main_ppo "${ARGS[@]}" 2>&1 | tee -a "$LOG_FILE" &
PY_PID=$!

set +e
wait $PY_PID
RC=$?
set -e
log "Python exited with code $RC"

if [[ ${REQUEUE_NEEDED:-0} -eq 1 ]]; then
  log "Trying to requeue current job ${SLURM_JOB_ID} ..."
  if scontrol requeue "${SLURM_JOB_ID}"; then
    log "Requeue OK for ${SLURM_JOB_ID}"
  else
    log "Requeue FAILED (exit=$?). Falling back to sbatch self-submit ..."
    NEW_ID=$(sbatch --parsable "$SCRIPT_PATH")
    log "Submitted new job: ${NEW_ID}"
  fi
fi

log "=== Done ==="
