#!/bin/bash
# Warm up an LHCA adapter for one setting: generate rollouts with the base model, then train
# the LoRA adapter offline on them. The adapter path is printed at the end; pass it to
# scripts/train.sh as ADAPTER.
#
#   bash scripts/warmup.sh ENV MODEL FUTURE [bidi]
#
#   ENV     alfworld | sokoban | babyai
#   MODEL   1.5b | 3b | 7b        (babyai: 7b)
#   FUTURE  o_final | full_traj | return_r
#   bidi    train the LHCA-BIDI adapter (block-mask layout) instead of the causal one
#
# Environment variables:
#   WARMUP_DIR  rollouts and adapters (default <repo>/runs/warmup)
#   N_GPUS      GPUs on the node (default 8)
#
# Rollouts are shared by the futures of one (ENV, MODEL) and generated once.
set -euo pipefail
set -x

ENV_NAME=${1:?ENV}
MODEL=${2:?MODEL}
FUTURE=${3:?FUTURE}
LAYOUT=${4:-causal}
case "$LAYOUT" in causal|bidi) ;; *) echo "4th argument must be bidi (or omitted), got '$LAYOUT'" >&2; exit 1 ;; esac
N_GPUS=${N_GPUS:-8}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WARMUP_DIR=${WARMUP_DIR:-${REPO_ROOT}/runs/warmup}
cd "$REPO_ROOT"

case "$MODEL" in
    1.5b) MODEL_PATH=Qwen/Qwen2.5-1.5B-Instruct ;;
    3b)   MODEL_PATH=Qwen/Qwen2.5-3B-Instruct ;;
    7b)   MODEL_PATH=Qwen/Qwen2.5-7B-Instruct ;;
    *) echo "MODEL must be 1.5b, 3b or 7b" >&2; exit 1 ;;
esac

# Offline adapter settings per setting: max sequence length, per-GPU batch size, epochs.
EPOCHS=2
case "${ENV_NAME}_${MODEL}_${FUTURE}" in
    alfworld_1.5b_o_final)   MAX_LEN=2048; BS=12 ;;
    alfworld_1.5b_full_traj) MAX_LEN=4096; BS=12 ;;
    alfworld_3b_o_final)     MAX_LEN=2048; BS=96 ;;
    alfworld_3b_full_traj)   MAX_LEN=4096; BS=48 ;;
    alfworld_7b_o_final)     MAX_LEN=2048; BS=24; EPOCHS=5 ;;
    alfworld_7b_full_traj)   MAX_LEN=4096; BS=24 ;;
    sokoban_1.5b_o_final)    MAX_LEN=4096; BS=12 ;;
    sokoban_1.5b_full_traj)  MAX_LEN=8192; BS=12 ;;
    sokoban_3b_o_final)      MAX_LEN=4096; BS=96 ;;
    sokoban_3b_full_traj)    MAX_LEN=8192; BS=24 ;;
    sokoban_7b_o_final)      MAX_LEN=4096; BS=48 ;;
    sokoban_7b_full_traj)    MAX_LEN=8192; BS=12 ;;
    babyai_7b_return_r)      MAX_LEN=4096; BS=12 ;;
    babyai_7b_full_traj)     MAX_LEN=8192; BS=12 ;;
    *) echo "unsupported setting: ${ENV_NAME} ${MODEL} ${FUTURE}" >&2; exit 1 ;;
esac
TRAINER_MODULE=warmup.adapter.trainer
CONFIG=configs/train_0.yaml
NAME=${ENV_NAME}_${MODEL}_${FUTURE}
if [ "$LAYOUT" = bidi ]; then
    # LHCA-BIDI adapters: same max length and epochs, their own per-GPU batch sizes.
    case "${ENV_NAME}_${MODEL}_${FUTURE}" in
        alfworld_1.5b_o_final|alfworld_1.5b_full_traj) BS=12 ;;
        alfworld_3b_o_final)     BS=24 ;;
        alfworld_3b_full_traj)   BS=12 ;;
        alfworld_7b_o_final)     BS=12 ;;
        alfworld_7b_full_traj)   BS=6 ;;
        sokoban_1.5b_o_final|sokoban_1.5b_full_traj) BS=12 ;;
        sokoban_3b_o_final)      BS=12 ;;
        sokoban_3b_full_traj)    BS=6 ;;
        sokoban_7b_o_final)      BS=6 ;;
        sokoban_7b_full_traj)    BS=3 ;;
        babyai_7b_return_r)      BS=24 ;;
        babyai_7b_full_traj)     BS=3 ;;
    esac
    TRAINER_MODULE=warmup.adapter_bidi.trainer
    CONFIG=../adapter/configs/train_0.yaml
    NAME=${NAME}_bidi
fi

# 1. Rollouts from the base model at temperature 1.0: ALFWorld 32 rounds x 16 games x 8,
#    Sokoban 16 rounds x 32 boards x 16, BabyAI 16 rounds x 16 tasks x 8.
ROLLOUT_NAME=${ENV_NAME}_${MODEL}
NUM_ROUNDS=$(case "$ENV_NAME" in alfworld) echo 32 ;; *) echo 16 ;; esac)
TRAIN_DATA_SIZE=$(case "$ENV_NAME" in sokoban) echo 32 ;; *) echo 16 ;; esac)
ROLLOUTS="${WARMUP_DIR}/rollouts/${ROLLOUT_NAME}"
if [ ! -f "${ROLLOUTS}/train_rollouts.parquet" ]; then
    RUN_ROOT="${WARMUP_DIR}/rollouts" RUN_NAME="$ROLLOUT_NAME" MODEL_PATH="$MODEL_PATH" N_GPUS="$N_GPUS" NUM_ROUNDS=$NUM_ROUNDS TRAIN_DATA_SIZE=$TRAIN_DATA_SIZE \
        bash "warmup/traj_gen/run_${ENV_NAME}.sh"
fi

# 2. Offline adapter training.
OUT_BASE="${WARMUP_DIR}/adapters/${NAME}"
TRAINER_MODULE=$TRAINER_MODULE N_GPUS=$N_GPUS bash warmup/adapter/trainer_launch.sh "$CONFIG" "$NAME" \
    model.model_path="$MODEL_PATH" \
    "data.train_files=[${ROLLOUTS}/train_rollouts.parquet]" \
    "data.val_files=[${ROLLOUTS}/val_rollouts.parquet]" \
    data.input_type="$FUTURE" \
    data.max_length=$MAX_LEN \
    data.batch_size=$BS \
    data.val_batch_size=$BS \
    training.num_epochs=$EPOCHS \
    logging.output_dir="$OUT_BASE" \
    logging.wandb_run_name="$NAME"

ADAPTER=$(ls -d "${OUT_BASE}"/*/final | tail -1)
echo "Adapter: ${ADAPTER}"
