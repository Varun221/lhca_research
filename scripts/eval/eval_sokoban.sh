# Evaluate a trained Sokoban checkpoint — no training, no credit assignment, just val metrics.
#
# ONE process: loads the checkpoint + builds vLLM once, then runs validation N_EVALS times
# (trainer.val_repeats). The Sokoban eval set is not fixed — each repeat draws a fresh random
# batch of val puzzles (the env RNG advances per reset), so N_EVALS x VAL_DATA_SIZE distinct
# puzzles are scored from a single checkpoint load. Only logs metrics (val/success_rate, ...),
# one wandb step per repeat.
#
# Usage (CKPT and RUN_NAME are required; RUN_NAME is the wandb + output run name):
#   CKPT=runs/sokoban/<run>/checkpoints/global_step_150 RUN_NAME=my_eval bash scripts/eval/eval_sokoban.sh
#
# CKPT must be an FSDP sharded checkpoint dir named `global_step_<N>` containing
# `actor/model_world_size_<W>_rank_*.pt`, with W == N_GPUS (default 8). With trainer.val_only=True the
# loader SKIPS the optimizer shards, so only the model + extra_state shards are needed.
# MODEL_PATH is the base arch the shards load onto (default 1.5B). vLLM runs TP=1 at
# gpu_memory_utilization 0.6, or TP=2 at 0.4 when MODEL_PATH is a 7B model.
set -euxo pipefail
export VLLM_ATTENTION_BACKEND=XFORMERS
export RAY_DASHBOARD_AGENT_CHECK_PARENT_INTERVAL_S=0

# Cap per-worker BLAS/OMP thread pools to 1 (Sokoban launches hundreds of env workers;
# nproc-wide pools each -> thread oversubscription -> workers hang during Ray registration).
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

CKPT="${CKPT:?set CKPT=<path to global_step_N checkpoint dir>}"
CKPT="$(cd "${CKPT}" && pwd)"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}"
N_EVALS="${N_EVALS:-5}"
N_GPUS="${N_GPUS:-8}"
case "${MODEL_PATH}" in
    *7B*|*7b*) ROLLOUT_TP=2; ROLLOUT_GMU=0.4 ;;
    *)    ROLLOUT_TP=1; ROLLOUT_GMU=0.6 ;;
esac
val_data_size="${VAL_DATA_SIZE:-128}"
num_cpus_per_env_worker=0.1

export RAY_ADDRESS=local
RAY_TMP_DIR="/tmp/ray_$(head -c 6 /dev/urandom | od -An -tx1 | tr -d ' \n')"
export RAY_TMPDIR="${RAY_TMP_DIR}"
DASHBOARD_PORT_CHOICES=(8265 8270 8272 8275 8280 8285 8290 8295 8300 8305)
RAY_DASHBOARD_PORT=${DASHBOARD_PORT_CHOICES[$RANDOM % ${#DASHBOARD_PORT_CHOICES[@]}]}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUNS_DIR="${RUNS_DIR:-${REPO_ROOT}/runs}"
DATA_DIR="${DATA_DIR:-$HOME/data/verl-agent}"
RUN_NAME="${RUN_NAME:?set RUN_NAME=<wandb/output run name for this eval>}"
OUTPUT_DIR="${RUNS_DIR}/sokoban/${RUN_NAME}"
mkdir -p "${OUTPUT_DIR}"
cd "${REPO_ROOT}"

echo "=== Eval ${CKPT} | ${N_EVALS} x ${val_data_size} random puzzles (one process) | out ${OUTPUT_DIR} ==="

# Dummy parquets only indicate modality (text) + size; puzzles are generated at runtime.
python3 -m examples.data_preprocess.prepare --mode 'text' --local_dir ${DATA_DIR}/sokoban --train_data_size 16 --val_data_size $val_data_size

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.train_files=${DATA_DIR}/sokoban/text/train.parquet \
    data.val_files=${DATA_DIR}/sokoban/text/test.parquet \
    data.train_batch_size=16 \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=2048 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    \
    actor_rollout_ref.model.path=${MODEL_PATH} \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP} \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GMU} \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    \
    env.env_name=Sokoban \
    env.seed=0 \
    env.max_steps=15 \
    env.history_length=2 \
    env.rollout.n=1 \
    env.sokoban.dim_room=[5,5] \
    env.sokoban.num_boxes=1 \
    env.sokoban.search_depth=30 \
    env.sokoban.mode='tiny_rgb_array' \
    env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
    \
    +ray_init.dashboard_port=${RAY_DASHBOARD_PORT} \
    +ray_init._temp_dir="${RAY_TMP_DIR}" \
    \
    trainer.logger=['console'] \
    trainer.project_name=lhca_research \
    trainer.experiment_name="${RUN_NAME}" \
    trainer.n_gpus_per_node=${N_GPUS} \
    trainer.nnodes=1 \
    trainer.ray_wait_register_center_timeout=1800 \
    trainer.val_only=True \
    trainer.val_repeats=${N_EVALS} \
    trainer.val_before_train=True \
    trainer.resume_mode=resume_path \
    trainer.resume_from_path="${CKPT}" \
    trainer.default_local_dir="${OUTPUT_DIR}/checkpoints" \
    trainer.bypass_mode_skip_old_prob=True ${CLI_OVERRIDES:-} "$@" 2>&1 | tee "${OUTPUT_DIR}/eval.log"

# The eval run itself is wandb-free (console logger). Parse the per-repeat val metrics out of
# the log: log each repeat to wandb as a step plus the across-repeat mean/std as summary scalars.
echo "=== Eval done. Logging parsed metrics to wandb (${WANDB_EVAL_PROJECT:-lhca_research}) ==="
python3 "${SCRIPT_DIR}/eval_log_to_wandb.py" \
    --log "${OUTPUT_DIR}/eval.log" \
    --project "${WANDB_EVAL_PROJECT:-lhca_research}" \
    --run-name "${RUN_NAME}" \
    --ckpt "${CKPT}" --model-path "${MODEL_PATH}"

echo "=== Per-repeat val metrics in ${OUTPUT_DIR}/eval.log (grep 'val/') ==="
