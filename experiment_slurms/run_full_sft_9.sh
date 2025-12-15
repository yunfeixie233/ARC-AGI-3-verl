#!/bin/bash
# User prompt: 再给我五个run_full_sft_{n}.sh，我跑完再给你
# Variant 9: 16k context, global≈512 (per_device=1, grad_acc=4), LR=6.5e-6, warmup=0.08, steps=3600

#SBATCH --job-name=llama-full-sft-9
#SBATCH --account=av_alpamayo_cosmos
#SBATCH --partition=batch_block7,polar,grizzly,polar3,polar4
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=04:00:00
#SBATCH --output=logs/full_sft_9_%j.out
#SBATCH --error=logs/full_sft_9_%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120

set -euxo pipefail

if [ -n "${SLURM_JOB_ID:-}" ]; then
  on_signal() {
    echo "Caught signal; requeue current job $SLURM_JOB_ID"
    scontrol requeue $SLURM_JOB_ID || true
  }
  trap on_signal SIGTERM SIGUSR1
fi

#####################
# Environment Setup
#####################
export HF_HOME=/lustre/fsw/portfolios/av/projects/av_research/users/shiyil/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=1
export DISABLE_VERSION_CHECK=1
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_SOCKET_NTHREADS=1
export NCCL_NSOCKS_PERTHREAD=1
export OMP_NUM_THREADS=2
export NCCL_IB_PCI_RELAXED_ORDERING=1
export NCCL_CROSS_NIC=1
export CUDA_DEVICE_MAX_CONNECTIONS=1

#####################
# Paths and Config
#####################
PROJECT_ROOT="/lustre/fsw/portfolios/av/projects/av_research/users/shiyil/llama-factory"
HF_HOME="/lustre/fsw/portfolios/av/projects/av_research/users/shiyil/hf_cache"
BASE_IMAGE="/lustre/fsw/portfolios/av/projects/av_research/users/shiyil/containers/llama-factory-custom-2025-09-06.sqsh"
TOKENIZED_PATH="/lustre/fsw/portfolios/av/projects/av_research/users/shiyil/llama-factory/cache/cosmos_edit_data"

cd ${PROJECT_ROOT}

echo "START TIME: $(date)"

DATE=$(TZ=Asia/Shanghai date '+%Y_%m_%d_%H_%M_%S')
GPUS_PER_NODE=${SLURM_GPUS_PER_TASK:-1}
NNODES=${SLURM_NNODES:-1}
RUN_NAME=${RUN_NAME:-"cosmos_sft9_${NNODES}n${GPUS_PER_NODE}g_full"}
OUTPUT_DIR=${OUTPUT_DIR:-"${PROJECT_ROOT}/saves/Qwen2.5-VL-7B-Instruct/full9/${RUN_NAME}"}
NODE_RANK=${SLURM_PROCID:-0}
MODEL_NAME="Qwen/Qwen2.5-VL-7B-Instruct"
ACCELERATOR_CONFIG="${PROJECT_ROOT}/acc_configs/zero2.yaml"

# Long-context with stable global batch, longer training
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-1}
GRADIENT_ACC=${GRADIENT_ACC:-4}
WORLD=$(( (${SLURM_GPUS_PER_TASK:-1}) * (${SLURM_NNODES:-1}) ))
BATCH_SIZE=$((PER_DEVICE_BATCH_SIZE * WORLD * GRADIENT_ACC))
NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS:-1}
LR_RATE=${LR_RATE:-6.5e-6}
WARMUP_RATIO=${WARMUP_RATIO:-0.08}
export WORLD_SIZE=$(( (${SLURM_GPUS_PER_TASK:-1}) * (${SLURM_NNODES:-1}) ))

SEED=${SEED:-42}
MAX_STEPS=${MAX_STEPS:-3600}

if [ -n "${SLURM_JOB_ID:-}" ]; then
  export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
else
  export MASTER_ADDR="localhost"
fi
export MASTER_PORT=${MASTER_PORT:-$(( 42000 + (${SLURM_JOB_ID:-$$} % 20000) ))}

#####################
# Checkpoint Resuming
#####################
LATEST_CHECKPOINT=""
LATEST_COMPLETE_CHECKPOINT=""

if [[ -d "${OUTPUT_DIR}" ]]; then
  if compgen -G "${OUTPUT_DIR}/checkpoint-*" > /dev/null; then
    mapfile -t CKPTS < <(ls -d "${OUTPUT_DIR}"/checkpoint-* | \
      sed -E 's/.*checkpoint-([0-9]+)/\1 \0/' | sort -n | cut -d' ' -f2)
    if [[ ${#CKPTS[@]} -gt 0 ]]; then
      LATEST_CHECKPOINT="${CKPTS[-1]}"
      for d in "${CKPTS[@]}"; do
        if [[ -f "$d/model.safetensors.index.json" ]] && compgen -G "$d/model-*-of-*.safetensors" > /dev/null; then
          LATEST_COMPLETE_CHECKPOINT="$d"
        fi
      done
    fi
  fi
fi

if [[ -n "${LATEST_COMPLETE_CHECKPOINT}" ]]; then
  echo "Resuming from complete checkpoint: ${LATEST_COMPLETE_CHECKPOINT}"
  RESUME_ARGS="--resume_from_checkpoint ${LATEST_COMPLETE_CHECKPOINT}"
else
  if [[ -n "${LATEST_CHECKPOINT}" ]]; then
    echo "Latest checkpoint exists but incomplete: ${LATEST_CHECKPOINT}. Starting from previous complete or scratch."
  fi
  echo "Starting training from scratch."
  RESUME_ARGS=""
fi

#####################
# Deepspeed Hostfile
#####################
LOG_DIR="${OUTPUT_DIR}_logs9"
mkdir -p ${LOG_DIR}
HOSTFILE_PATH="${LOG_DIR}/${SLURM_JOB_ID:-$$}_hostfile"

if [ -n "${SLURM_JOB_ID:-}" ]; then
  scontrol show hostnames "$SLURM_JOB_NODELIST" | while read host; do echo "$host slots=$GPUS_PER_NODE"; done > ${HOSTFILE_PATH}
else
  echo "localhost slots=$GPUS_PER_NODE" > ${HOSTFILE_PATH}
fi

echo "--- Distributed Training Info ---"
echo "MASTER_ADDR: $MASTER_ADDR"
echo "MASTER_PORT: $MASTER_PORT"
echo "NNODES: $NNODES"
echo "GPUS_PER_NODE: $GPUS_PER_NODE"
echo "WORLD_SIZE: $WORLD_SIZE"
echo "NODE_RANK: $NODE_RANK"
echo "OUTPUT_DIR: $OUTPUT_DIR"
echo "GLOBAL_BATCH: $BATCH_SIZE (per_device=${PER_DEVICE_BATCH_SIZE} x grad_acc=${GRADIENT_ACC} x world=${WORLD})"
echo "---------------------------------"

#####################
# Launch Training
#####################
srun \
  --ntasks=$NNODES \
  --container-image="${BASE_IMAGE}" \
  --container-mounts="/lustre:/lustre" \
  --container-writable \
  /bin/bash -c "
    set -euxo pipefail
    cd ${PROJECT_ROOT}

    export HF_HOME=${HF_HOME}
    export HF_HUB_ENABLE_HF_TRANSFER=${HF_HUB_ENABLE_HF_TRANSFER}
    export DISABLE_VERSION_CHECK=${DISABLE_VERSION_CHECK}
    export NCCL_ASYNC_ERROR_HANDLING=${NCCL_ASYNC_ERROR_HANDLING}
    export NCCL_SOCKET_NTHREADS=${NCCL_SOCKET_NTHREADS}
    export NCCL_NSOCKS_PERTHREAD=${NCCL_NSOCKS_PERTHREAD}
    export OMP_NUM_THREADS=${OMP_NUM_THREADS}
    export NCCL_IB_PCI_RELAXED_ORDERING=${NCCL_IB_PCI_RELAXED_ORDERING}
    export NCCL_CROSS_NIC=${NCCL_CROSS_NIC}
    export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS}
    export MASTER_ADDR=${MASTER_ADDR}
    export MASTER_PORT=${MASTER_PORT}
    export WORLD_SIZE=${WORLD_SIZE}

    echo '--- Starting LLaMA Factory full SFT training (variant 9) inside container ---'

    rm -rf /root/.local/lib/python3.10/site-packages/llamafactory* \
           /usr/local/lib/python3.10/dist-packages/llamafactory* 2>/dev/null || true
    python3 -m pip cache purge || true
    python3 -m pip install liger-kernel
    python3 -m pip install -e . --no-build-isolation

    python3 -m accelerate.commands.launch \
        --config_file ${ACCELERATOR_CONFIG}  \
        --deepspeed_hostfile ${HOSTFILE_PATH} \
        --num_machines ${NNODES} \
        --num_processes \$WORLD_SIZE \
        --main_process_ip \$MASTER_ADDR \
        --main_process_port \$MASTER_PORT \
        --machine_rank \$SLURM_PROCID \
        src/train.py \
        --model_name_or_path ${MODEL_NAME} \
        --stage sft \
        --do_train ${RESUME_ARGS} \
        --tokenized_path ${TOKENIZED_PATH} \
        --template qwen2_vl \
        --finetuning_type full \
        --output_dir ${OUTPUT_DIR} \
        --learning_rate ${LR_RATE} \
        --num_train_epochs ${NUM_TRAIN_EPOCHS} \
        --per_device_train_batch_size ${PER_DEVICE_BATCH_SIZE} \
        --gradient_accumulation_steps ${GRADIENT_ACC} \
        --optim adamw_torch_fused \
        --weight_decay 0.05 \
        --logging_steps 150 \
        --lr_scheduler_type cosine \
        --warmup_ratio ${WARMUP_RATIO} \
        --ddp_timeout 1800000000 \
        --save_total_limit 12 \
        --overwrite_output_dir false \
        --save_strategy "steps" \
        --save_steps 100 \
        --ddp_find_unused_parameters false \
        --trust_remote_code true \
        --enable_liger_kernel true \
        --flash_attn fa2 \
        --preprocessing_num_workers 2 \
        --dataloader_num_workers 4 \
        --dataloader_pin_memory true \
        --max_grad_norm 0.5 \
        --bf16 \
        --gradient_checkpointing \
        --seed ${SEED} \
        --max_steps ${MAX_STEPS} \
        --cutoff_len 16384
"
echo "END TIME: $(date)"




