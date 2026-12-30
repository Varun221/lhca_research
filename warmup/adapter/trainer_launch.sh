#!/bin/bash
# Launch LHCA training with proper logging.
# Usage: bash trainer_launch.sh <config_path> [run_name]
# Example: bash trainer_launch.sh configs/exp_rank32.yaml exp_rank32
#
# If run_name is omitted, derives it from config filename.
# Creates output dir and tees all output (compile, training, errors) to full.log.
set -eo pipefail

CONFIG="${1:?Usage: trainer_launch.sh <config_path> [run_name]}"
RUN_NAME="${2:-$(basename ${CONFIG} .yaml)}"

# Append date to run_name
RUN_NAME="${RUN_NAME}_$(date +%Y%m%d_%H%M%S)"

# Any args past run_name are forwarded verbatim as OmegaConf dotlist overrides.
EXTRA_OVERRIDES=("${@:3}")

# Read output_dir from the config after applying the CLI overrides, so a
# logging.output_dir= override lands full.log next to the checkpoints.
OUTPUT_BASE=$(python -c "
import sys
from omegaconf import OmegaConf
from pathlib import Path
cfg = OmegaConf.load(Path('$(dirname $0)') / '${CONFIG}')
cfg.merge_with(OmegaConf.from_dotlist(sys.argv[1:]))
print(cfg.logging.output_dir)
" "${EXTRA_OVERRIDES[@]}")

OUTPUT_DIR="${OUTPUT_BASE}/${RUN_NAME}"
mkdir -p "${OUTPUT_DIR}"

echo "=== LHCA Training ==="
echo "  Config: ${CONFIG}"
echo "  Run: ${RUN_NAME}"
echo "  Output: ${OUTPUT_DIR}"
echo ""

# Run from the repo root so the `warmup.*` package imports resolve, and launch
# the trainer as a module. CONFIG stays relative to the trainer.py dir (resolved inside).
cd "$(dirname "$0")/../.."

# Use torchrun for DDP on N_GPUS GPUs (default 8)
NUM_GPUS=${N_GPUS:-8}
MASTER_PORT=${MASTER_PORT:-29500}
if [ "$NUM_GPUS" -gt 1 ]; then
    echo "  GPUs: ${NUM_GPUS} (DDP, port=${MASTER_PORT})"
    torchrun --nproc_per_node=${NUM_GPUS} --master_port=${MASTER_PORT} -m ${TRAINER_MODULE:-warmup.adapter.trainer} "${CONFIG}" "logging.run_name=${RUN_NAME}" "${EXTRA_OVERRIDES[@]}" 2>&1 | tee "${OUTPUT_DIR}/full.log"
else
    echo "  GPUs: 1 (single)"
    python -m ${TRAINER_MODULE:-warmup.adapter.trainer} "${CONFIG}" "logging.run_name=${RUN_NAME}" "${EXTRA_OVERRIDES[@]}" 2>&1 | tee "${OUTPUT_DIR}/full.log"
fi

echo ""
echo "=== Training complete ==="
echo "  Adapter: ${OUTPUT_DIR}/final"
echo "  Log: ${OUTPUT_DIR}/full.log"
