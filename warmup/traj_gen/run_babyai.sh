#!/bin/bash
# BabyAI trajectory generation (text mode). Sibling of run_sokoban.sh. Run from the repo root.
#
# Usage:
#   RUN_ROOT=warmup/data/babyai_gen RUN_NAME=step0 bash warmup/traj_gen/run_babyai.sh
#   RUN_ROOT=warmup/data RUN_NAME=grpo_step60 MODEL_PATH=... TRAIN_DATA_SIZE=32 GROUP_SIZE=8 NUM_ROUNDS=4 \
#     bash warmup/traj_gen/run_babyai.sh
#
# Needs gymnasium and minigrid (installed by install.sh).
set -xeo pipefail

# Cap per-worker BLAS/OMP thread pools to 1. Many env
# workers each spinning numpy pools sized to nproc thrashes the box; Ray manages
# worker parallelism separately.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export RAY_ADDRESS=local
RAY_TMP_DIR="/tmp/ray_$(head -c 6 /dev/urandom | od -An -tx1 | tr -d ' \n')"
export RAY_TMPDIR="${RAY_TMP_DIR}"
DASHBOARD_PORT_CHOICES=(8265 8270 8272 8275 8280 8285 8290 8295 8300 8305)
RAY_DASHBOARD_PORT=${DASHBOARD_PORT_CHOICES[$RANDOM % ${#DASHBOARD_PORT_CHOICES[@]}]}

# ---- Configurable parameters ----
MODEL_PATH=${MODEL_PATH:-"Qwen/Qwen2.5-1.5B-Instruct"}
TRAIN_DATA_SIZE=${TRAIN_DATA_SIZE:-32}
VAL_DATA_SIZE=${VAL_DATA_SIZE:-64}
NUM_ROUNDS=${NUM_ROUNDS:-1}
MAX_STEPS=${MAX_STEPS:-20}   # match the reference babyai's effective horizon (multi_turn.max_assistant_turns=20)
TEMPERATURE=${TEMPERATURE:-1.0}
N_GPUS=${N_GPUS:-8}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.6}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-5120}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-512}
NUM_CPUS_PER_ENV_WORKER=${NUM_CPUS_PER_ENV_WORKER:-0.1}
HISTORY_LENGTH=${HISTORY_LENGTH:-5}
SEED=${SEED:-42}
GROUP_SIZE=${GROUP_SIZE:-8}
DATA_IDX_START=${DATA_IDX_START:-0}
ENABLE_THINKING=${ENABLE_THINKING:-""}

# ---- Output directory ----
if [ -z "${RUN_NAME}" ]; then
    echo "ERROR: RUN_NAME must be set before running this script." >&2
    exit 1
fi
if [ -z "${RUN_ROOT}" ]; then
    echo "ERROR: RUN_ROOT must be set before running this script." >&2
    exit 1
fi
OUTPUT_DIR="${RUN_ROOT}/${RUN_NAME}"
mkdir -p "${OUTPUT_DIR}"

echo "=== BabyAI trajectory generation: ${OUTPUT_DIR} ==="
echo "=== ${NUM_ROUNDS} rounds x ${TRAIN_DATA_SIZE} tasks x ${GROUP_SIZE} rollouts = $((NUM_ROUNDS * TRAIN_DATA_SIZE * GROUP_SIZE)) total rollouts ==="

# ---- Data preparation (dummy parquets for verl: only encodes modality + size) ----
python3 -m examples.data_preprocess.prepare \
    --mode 'text' \
    --train_data_size $TRAIN_DATA_SIZE \
    --val_data_size $VAL_DATA_SIZE

# ---- Launch trajectory generation ----
python3 -m warmup.traj_gen.generate_trajectories_babyai \
    --model_path "$MODEL_PATH" \
    --train_data_size $TRAIN_DATA_SIZE \
    --val_data_size $VAL_DATA_SIZE \
    --num_rounds $NUM_ROUNDS \
    --max_steps $MAX_STEPS \
    --temperature $TEMPERATURE \
    --n_gpus $N_GPUS \
    --gpu_memory_utilization $GPU_MEMORY_UTILIZATION \
    --max_prompt_length $MAX_PROMPT_LENGTH \
    --max_response_length $MAX_RESPONSE_LENGTH \
    --num_cpus_per_env_worker $NUM_CPUS_PER_ENV_WORKER \
    --history_length $HISTORY_LENGTH \
    --seed $SEED \
    --ray_dashboard_port $RAY_DASHBOARD_PORT \
    --ray_temp_dir "$RAY_TMP_DIR" \
    --group_size $GROUP_SIZE \
    --data_idx_start $DATA_IDX_START \
    --output_dir "$OUTPUT_DIR" \
    ${ENABLE_THINKING:+--enable_thinking $ENABLE_THINKING} 2>&1 | tee "${OUTPUT_DIR}/traj_gen.log"
