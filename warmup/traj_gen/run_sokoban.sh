#!/bin/bash
# Sokoban trajectory generation (text mode). Run from the repo root.
#
# Usage:
#   RUN_ROOT=warmup/data/sokoban_gen RUN_NAME=step0_32x16x4 bash warmup/traj_gen/run_sokoban.sh
#   RUN_ROOT=warmup/data RUN_NAME=grpo_step60 MODEL_PATH=... TRAIN_DATA_SIZE=32 GROUP_SIZE=16 NUM_ROUNDS=4 \
#     bash warmup/traj_gen/run_sokoban.sh
#
# Example (Qwen2.5-1.5B, 32 boards x 16 rollouts x 4 rounds = 2048 trajs, text ASCII):
#   RUN_ROOT=warmup/data/sokoban_grpo1p5b_gen_temp1p0 RUN_NAME=step0 \
#     MODEL_PATH=Qwen/Qwen2.5-1.5B-Instruct \
#     TRAIN_DATA_SIZE=32 GROUP_SIZE=16 NUM_ROUNDS=4 TEMPERATURE=1.0 \
#     bash warmup/traj_gen/run_sokoban.sh
#
# Needs gym_sokoban (installed by install.sh).
#
# Matches the Sokoban training setup: 1.5B, 32 boards x 16 rollouts,
# dim_room 5x5, 1 box, search_depth 30, tiny_rgb_array (text), max_steps 15, history_length 2.
set -xeo pipefail

# Cap per-worker BLAS/OMP thread pools to 1. With 512 env
# workers (32*16) each spinning numpy/torch pools sized to nproc (96), the box
# thrashes (load avg ~100) and worker spawn stalls. Sokoban's generate_room A*
# search is CPU-heavy, making this worse. Capping removes the thread storm; Ray
# manages worker parallelism separately. REQUIRED for the full 512-worker run.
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
NUM_ROUNDS=${NUM_ROUNDS:-16}
MAX_STEPS=${MAX_STEPS:-15}
TEMPERATURE=${TEMPERATURE:-1.0}
N_GPUS=${N_GPUS:-8}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.6}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-2048}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-512}
NUM_CPUS_PER_ENV_WORKER=${NUM_CPUS_PER_ENV_WORKER:-0.1}
HISTORY_LENGTH=${HISTORY_LENGTH:-2}   # match GRPO training (env.history_length default = 2 -> SOKOBAN_TEMPLATE)
SEED=${SEED:-42}
GROUP_SIZE=${GROUP_SIZE:-16}
# Sokoban board knobs
DIM_ROOM=${DIM_ROOM:-"5,5"}
NUM_BOXES=${NUM_BOXES:-1}
SEARCH_DEPTH=${SEARCH_DEPTH:-30}
SOKOBAN_MODE=${SOKOBAN_MODE:-"tiny_rgb_array"}   # tiny_rgb_array = text/ASCII (non-VL)
PROMPT_TEMPLATE=${PROMPT_TEMPLATE:-""}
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

echo "=== Sokoban trajectory generation: ${OUTPUT_DIR} ==="
echo "=== ${NUM_ROUNDS} rounds x ${TRAIN_DATA_SIZE} boards x ${GROUP_SIZE} rollouts = $((NUM_ROUNDS * TRAIN_DATA_SIZE * GROUP_SIZE)) total rollouts ==="

# ---- Data preparation (dummy parquets for verl: only encodes modality + size) ----
python3 -m examples.data_preprocess.prepare \
    --mode 'text' \
    --train_data_size $TRAIN_DATA_SIZE \
    --val_data_size $VAL_DATA_SIZE

# ---- Launch trajectory generation ----
python3 -m warmup.traj_gen.generate_trajectories_sokoban \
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
    --dim_room "$DIM_ROOM" \
    --num_boxes $NUM_BOXES \
    --search_depth $SEARCH_DEPTH \
    --sokoban_mode "$SOKOBAN_MODE" \
    --output_dir "$OUTPUT_DIR" \
    ${PROMPT_TEMPLATE:+--prompt_template $PROMPT_TEMPLATE} \
    ${ENABLE_THINKING:+--enable_thinking $ENABLE_THINKING} 2>&1 | tee "${OUTPUT_DIR}/traj_gen.log"
