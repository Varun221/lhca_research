# Evaluate a trained AlfWorld checkpoint — no training, no credit assignment, just val metrics.
#
# Runs validation ONCE per eval dataset (no val_repeats): first on the in-distribution
# eval set, then on the out-of-distribution eval set. Each pass is its own process that
# loads the checkpoint + builds vLLM, runs val_before_train, and logs straight to wandb.
#   - eval_in_distribution  -> wandb run  evalin_${RUN_NAME}
#   - eval_out_of_distribution -> wandb run  evalout_${RUN_NAME}
# Both go to wandb project ${PROJECT_NAME:-lhca_research}. val_data_size is frozen per split
# (140 in-distribution, 134 out-of-distribution).
#
# Usage (CKPT, RUN_NAME, MODEL are required; MODEL is 1p5b, 3b or 7b):
#   CKPT=runs/alfworld/<run>/checkpoints/global_step_150 RUN_NAME=my_eval MODEL=7b bash scripts/eval/eval_alfworld.sh

# CKPT must be an FSDP sharded checkpoint dir named `global_step_<N>` whose shard count
# equals N_GPUS (default 8). With trainer.val_only=True the loader skips the optimizer shards.
set -euxo pipefail
export VLLM_ATTENTION_BACKEND=XFORMERS
export NCCL_NVLS_ENABLE=0
export RAY_DASHBOARD_AGENT_CHECK_PARENT_INTERVAL_S=0

CKPT="${CKPT:?set CKPT=<path to global_step_N checkpoint dir>}"
CKPT="$(cd "${CKPT}" && pwd)"
MODEL="${MODEL:?set MODEL=1p5b, 3b or 7b}"
case "${MODEL}" in
    1p5b) MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}" ;;
    3b)   MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-3B-Instruct}" ;;
    7b)   MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}" ;;
    *)    echo "MODEL must be 1p5b, 3b or 7b, got '${MODEL}'" >&2; exit 1 ;;
esac
N_GPUS="${N_GPUS:-8}"
num_cpus_per_env_worker=0.1

# Frozen eval-set sizes: one per fixed AlfWorld eval split.
VAL_DATA_SIZE_ID=140
VAL_DATA_SIZE_OOD=134

EXTRA_ARGS=("$@")

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUNS_DIR="${RUNS_DIR:-${REPO_ROOT}/runs}"
DATA_DIR="${DATA_DIR:-$HOME/data/verl-agent}"
RUN_NAME="${RUN_NAME:?set RUN_NAME=<wandb/output run name for this eval>}"
cd "${REPO_ROOT}"

# Ray configurations
export RAY_ADDRESS=local
RAY_TMP_DIR="/tmp/ray_$(head -c 6 /dev/urandom | od -An -tx1 | tr -d ' \n')"
export RAY_TMPDIR="${RAY_TMP_DIR}"
DASHBOARD_PORT_CHOICES=(8265 8270 8272 8275 8280 8285 8290 8295 8300 8305)
RAY_DASHBOARD_PORT=${DASHBOARD_PORT_CHOICES[$RANDOM % ${#DASHBOARD_PORT_CHOICES[@]}]}

run_eval() {
    local eval_dataset="$1"
    local exp_name="$2"
    local val_data_size="$3"
    local output_dir="${RUNS_DIR}/alfworld/${exp_name}"
    mkdir -p "${output_dir}"

    echo "=== Eval ${CKPT} | ${eval_dataset} | ${val_data_size} goals | out ${output_dir} ==="

    # Dummy parquets only indicate modality/size (goals are sampled at runtime). One dir per eval
    # split: in-dist (140) and OOD (134) differ in size, so a shared parquet would race across evals.
    python3 -m examples.data_preprocess.prepare --mode 'text' --local_dir ${DATA_DIR}/alfworld_${eval_dataset} --train_data_size 16 --val_data_size $val_data_size

    python3 -m verl.trainer.main_ppo \
        algorithm.adv_estimator=grpo \
        algorithm.use_kl_in_reward=False \
        data.train_files=${DATA_DIR}/alfworld_${eval_dataset}/text/train.parquet \
        data.val_files=${DATA_DIR}/alfworld_${eval_dataset}/text/test.parquet \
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
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
        actor_rollout_ref.actor.fsdp_config.param_offload=True \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
        \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
        actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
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
        env.env_name=alfworld/AlfredTWEnv \
        env.seed=0 \
        env.max_steps=50 \
        env.rollout.n=1 \
        env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
        env.alfworld.eval_dataset="${eval_dataset}" \
        \
        +ray_init.dashboard_port=${RAY_DASHBOARD_PORT} \
        +ray_init._temp_dir="${RAY_TMP_DIR}" \
        \
        trainer.logger=['console','wandb'] \
        trainer.project_name="${PROJECT_NAME:-lhca_research}" \
        trainer.experiment_name="${exp_name}" \
        trainer.n_gpus_per_node=${N_GPUS} \
        trainer.nnodes=1 \
        trainer.val_only=True \
        trainer.val_before_train=True \
        trainer.resume_mode=resume_path \
        trainer.resume_from_path="${CKPT}" \
        trainer.default_local_dir="${output_dir}/checkpoints" \
        trainer.bypass_mode_skip_old_prob=True ${CLI_OVERRIDES:-} "${EXTRA_ARGS[@]}" 2>&1 | tee "${output_dir}/eval.log"
}

run_eval 'eval_in_distribution'      "evalin_${RUN_NAME}"   "${VAL_DATA_SIZE_ID}"
run_eval 'eval_out_of_distribution'  "evalout_${RUN_NAME}"  "${VAL_DATA_SIZE_OOD}"

echo "=== Both evals done. wandb project ${PROJECT_NAME:-lhca_research}, runs evalin_${RUN_NAME} / evalout_${RUN_NAME} ==="
