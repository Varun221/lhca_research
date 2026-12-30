#!/bin/bash
# Train one paper setting.
#
#   bash scripts/train.sh ENV MODEL METHOD [FUTURE] [hydra overrides...]
#
#   ENV     alfworld | sokoban | babyai
#   MODEL   1.5b | 3b | 7b            (babyai: 7b)
#   METHOD  grpo | gigpo | hcapo | prime | istar | lhca | gigpo_lhca | lhca_bidi
#   FUTURE  o_final | full_traj | return_r   (hcapo, lhca, gigpo_lhca, lhca_bidi; the paper's o_T is
#           o_final on ALFWorld/Sokoban and return_r on BabyAI, tau_{>t} is full_traj)
#
# Environment variables:
#   ADAPTER    optional warm-start LHCA adapter dir (lhca, gigpo_lhca, lhca_bidi), from scripts/warmup.sh;
#              unset, the adapter starts from the LoRA default init (identical to the base model)
#   SEED       env seed (default 0)
#   N_GPUS     GPUs on the node (default 8)
#   RUN_NAME   default: <env>_<model>_<method>[_<future>]_s<seed>_<date>
#   RUNS_DIR   where checkpoints and train.log go (default <repo>/runs)
#   DATA_DIR   where the dummy parquets go (default ~/data/verl-agent)
#
# Extra arguments are passed to verl.trainer.main_ppo as hydra overrides, e.g. the ablations
# in the README (actor_rollout_ref.model.lhca_do_no_harm=False, ...).
set -euo pipefail
set -x

ENV_NAME=${1:?ENV}
MODEL=${2:?MODEL}
METHOD=${3:?METHOD}
shift 3
FUTURE=""
case "$METHOD" in
    hcapo|lhca|gigpo_lhca|lhca_bidi) FUTURE=${1:?FUTURE}; shift ;;
esac
case "$FUTURE" in
    ""|o_final|full_traj|return_r) ;;
    *) echo "FUTURE must be o_final, full_traj or return_r, got '$FUTURE'" >&2; exit 1 ;;
esac

SEED=${SEED:-0}
N_GPUS=${N_GPUS:-8}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUNS_DIR=${RUNS_DIR:-${REPO_ROOT}/runs}
DATA_DIR=${DATA_DIR:-$HOME/data/verl-agent}
cd "$REPO_ROOT"

export VLLM_ATTENTION_BACKEND=XFORMERS
export NCCL_NVLS_ENABLE=0
export RAY_DASHBOARD_AGENT_CHECK_PARENT_INTERVAL_S=0
# Hundreds of env workers each spinning nproc-wide BLAS/OMP pools oversubscribe the CPU.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

case "$MODEL" in
    1.5b) MODEL_PATH=Qwen/Qwen2.5-1.5B-Instruct ;;
    3b)   MODEL_PATH=Qwen/Qwen2.5-3B-Instruct ;;
    7b)   MODEL_PATH=Qwen/Qwen2.5-7B-Instruct ;;
    *) echo "MODEL must be 1.5b, 3b or 7b" >&2; exit 1 ;;
esac

# ---- environment ----
case "$ENV_NAME" in
    alfworld)
        TRAIN_SIZE=16; GROUP=8; VAL_SIZE=140; MAX_PROMPT=2048; KL=0.01; VAL_TEMP=0.4; MINI=256
        ENV_ARGS=(env.env_name=alfworld/AlfredTWEnv env.max_steps=50 env.alfworld.eval_dataset=eval_in_distribution)
        ;;
    sokoban)
        TRAIN_SIZE=32; GROUP=16; VAL_SIZE=64; MAX_PROMPT=2048; KL=0.001; VAL_TEMP=0.4; MINI=256
        ENV_ARGS=(env.env_name=Sokoban env.max_steps=15 "env.sokoban.dim_room=[5,5]" env.sokoban.num_boxes=1
                  env.sokoban.search_depth=30 env.sokoban.mode=tiny_rgb_array
                  actor_rollout_ref.actor.clip_ratio=0.2 trainer.ray_wait_register_center_timeout=1800)
        # GRPO and GiGPO use a smaller PPO mini-batch on Sokoban.
        case "$METHOD" in grpo|gigpo) MINI=128 ;; esac
        ;;
    babyai)
        TRAIN_SIZE=16; GROUP=8; VAL_SIZE=200; MAX_PROMPT=5120; KL=0.01; VAL_TEMP=1.0; MINI=64
        ENV_ARGS=(env.env_name=babyai env.max_steps=20 env.history_length=5 actor_rollout_ref.rollout.max_model_len=5632)
        ;;
    *) echo "ENV must be alfworld, sokoban or babyai" >&2; exit 1 ;;
esac

# ---- memory settings per (env, model): rollout TP, micro-batches, FSDP offload ----
LHCA_MB=8; LHCA_OFFLOAD=False; ISTAR_MB=4
case "${ENV_NAME}_${MODEL}" in
    alfworld_1.5b) TP=2; PPO_MB=8; LP_MB=32; OFFLOAD=True ;;
    alfworld_3b)   TP=2; PPO_MB=8; LP_MB=16; OFFLOAD=True ;;
    sokoban_1.5b)  TP=1; PPO_MB=8; LP_MB=32; OFFLOAD=True ;;
    sokoban_3b)    TP=1; PPO_MB=8; LP_MB=16; OFFLOAD=True ;;
    alfworld_7b|sokoban_7b) TP=2; PPO_MB=4; LP_MB=4; OFFLOAD=True; LHCA_MB=4; LHCA_OFFLOAD=True ;;
    babyai_7b)     TP=2; PPO_MB=2; LP_MB=8; OFFLOAD=True; LHCA_MB=4; LHCA_OFFLOAD=True; ISTAR_MB=2 ;;
    *) echo "unsupported ENV/MODEL: ${ENV_NAME} ${MODEL}" >&2; exit 1 ;;
esac
# At 1.5B/3B the LHCA methods (and Sokoban GRPO/GiGPO) keep the actor on GPU.
case "${MODEL}_${METHOD}" in
    1.5b_lhca|1.5b_gigpo_lhca|1.5b_lhca_bidi|3b_lhca|3b_gigpo_lhca|3b_lhca_bidi) OFFLOAD=False; PPO_MB=16 ;;
esac
case "${ENV_NAME}_${MODEL}_${METHOD}" in
    sokoban_1.5b_grpo|sokoban_1.5b_gigpo) OFFLOAD=False; PPO_MB=16 ;;
    sokoban_3b_grpo|sokoban_3b_gigpo) OFFLOAD=False ;;
esac

# ---- hindsight temperature T_temp (paper Table: hindsight temperature) ----
temp_for() {  # method_family future
    local key="$1_${ENV_NAME}_${MODEL}_$2"
    case "$key" in
        hcapo_alfworld_1.5b_*) echo 5.0 ;;
        hcapo_alfworld_*)      echo 3.0 ;;
        hcapo_sokoban_1.5b_*)  echo 1.0 ;;
        hcapo_sokoban_*)       echo 5.0 ;;
        lhca_alfworld_1.5b_full_traj) echo 3.0 ;;
        lhca_alfworld_*)       echo 5.0 ;;
        lhca_sokoban_1.5b_o_final)    echo 5.0 ;;
        lhca_sokoban_3b_full_traj)    echo 1.0 ;;
        lhca_sokoban_*)        echo 3.0 ;;
        *_babyai_*)            echo 3.0 ;;
        *) echo "no T_temp for $key" >&2; exit 1 ;;
    esac
}

# Hindsight context lengths.
HIND_LEN=4096
if [ "$ENV_NAME" = babyai ]; then
    if [ "$FUTURE" = full_traj ]; then HIND_LEN=8192; LHCA_MB=2; else HIND_LEN=5632; fi
fi

TEMP=""
case "$METHOD" in
    hcapo) TEMP=$(temp_for hcapo "$FUTURE") ;;
    lhca|gigpo_lhca|lhca_bidi) TEMP=$(temp_for lhca "$FUTURE") ;;
esac

# ---- method ----
M=actor_rollout_ref.model
LHCA_ARGS=($M.lhca_enable=True $M.lhca_input_type=$FUTURE $M.lhca_max_length=$HIND_LEN
           $M.lhca_micro_batch_size=$LHCA_MB $M.lhca_param_offload=$LHCA_OFFLOAD
           $M.lhca_lr=$([ "$MODEL" = 7b ] && echo 1e-5 || echo 2e-5))
case "$METHOD" in
    grpo)
        METHOD_ARGS=(algorithm.adv_estimator=grpo) ;;
    gigpo)
        METHOD_ARGS=(algorithm.adv_estimator=gigpo algorithm.gigpo.mode=mean_norm algorithm.gigpo.step_advantage_w=1.0 algorithm.gamma=0.95) ;;
    hcapo)
        METHOD_ARGS=(algorithm.adv_estimator=grpo algorithm.hcapo_enable=True algorithm.hcapo_temp=$TEMP)
        case "$FUTURE" in
            full_traj) METHOD_ARGS+=(algorithm.hcapo_usefulltraj=True algorithm.hcapo_hindsight_max_prompt_length=$HIND_LEN) ;;
            return_r)  METHOD_ARGS+=(algorithm.hcapo_usereturnr=True) ;;
        esac
        [ "$ENV_NAME" = babyai ] && [ "$FUTURE" = full_traj ] && METHOD_ARGS+=(algorithm.hcapo_hindsight_micro_batch_size=2)
        ;;
    istar|prime)
        METHOD_ARGS=(algorithm.adv_estimator=grpo $M.istar_enable=True $M.istar_micro_batch_size=$ISTAR_MB)
        [ "$ENV_NAME" = babyai ] && METHOD_ARGS+=($M.istar_max_length=5632)
        [ "$METHOD" = prime ] && METHOD_ARGS+=(algorithm.istar_prime=True algorithm.istar_warmup_steps=0)
        ;;
    lhca)
        METHOD_ARGS=(algorithm.adv_estimator=grpo "${LHCA_ARGS[@]}" $M.lhca_temp=$TEMP
                     $M.lhca_adapter_path=${ADAPTER:-null}) ;;
    lhca_bidi)
        METHOD_ARGS=(algorithm.adv_estimator=grpo "${LHCA_ARGS[@]}" $M.lhca_bidi=True $M.lhca_temp=$TEMP
                     $M.lhca_adapter_path=${ADAPTER:-null}) ;;
    gigpo_lhca)
        METHOD_ARGS=(algorithm.adv_estimator=gigpo algorithm.gigpo.mode=mean_std_norm algorithm.gigpo.step_advantage_w=1.0
                     algorithm.gamma=0.95 "${LHCA_ARGS[@]}" $M.lhca_temp=$TEMP
                     $M.lhca_adapter_path=${ADAPTER:-null}) ;;
    *) echo "unknown METHOD $METHOD" >&2; exit 1 ;;
esac

RUN_NAME=${RUN_NAME:-${ENV_NAME}_${MODEL}_${METHOD}${FUTURE:+_$FUTURE}_s${SEED}_$(date +%Y%m%d_%H%M%S)}
OUTPUT_DIR="${RUNS_DIR}/${ENV_NAME}/${RUN_NAME}"
mkdir -p "$OUTPUT_DIR"

export RAY_ADDRESS=local
RAY_TMP_DIR="/tmp/ray_$(head -c 6 /dev/urandom | od -An -tx1 | tr -d ' \n')"
export RAY_TMPDIR="$RAY_TMP_DIR"
DASHBOARD_PORT_CHOICES=(8265 8270 8272 8275 8280 8285 8290 8295 8300 8305)
RAY_DASHBOARD_PORT=${DASHBOARD_PORT_CHOICES[$RANDOM % ${#DASHBOARD_PORT_CHOICES[@]}]}

# The parquets only set the modality and batch sizes; tasks are sampled by the env at runtime.
PARQUET_DIR="${DATA_DIR}/${ENV_NAME}"
python3 -m examples.data_preprocess.prepare --mode text --local_dir "$PARQUET_DIR" \
    --train_data_size $TRAIN_SIZE --val_data_size $VAL_SIZE

python3 -m verl.trainer.main_ppo \
    algorithm.use_kl_in_reward=False \
    data.train_files="$PARQUET_DIR/text/train.parquet" \
    data.val_files="$PARQUET_DIR/text/test.parquet" \
    data.train_batch_size=$TRAIN_SIZE \
    data.val_batch_size=$VAL_SIZE \
    data.max_prompt_length=$MAX_PROMPT \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=$MINI \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$PPO_MB \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=$KL \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.fsdp_config.param_offload=$OFFLOAD \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=$OFFLOAD \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$LP_MB \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$TP \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.temperature=$VAL_TEMP \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$LP_MB \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    env.seed=$SEED \
    env.rollout.n=$GROUP \
    env.resources_per_worker.num_cpus=0.1 \
    "${ENV_ARGS[@]}" \
    "${METHOD_ARGS[@]}" \
    +ray_init.dashboard_port=$RAY_DASHBOARD_PORT \
    +ray_init._temp_dir="$RAY_TMP_DIR" \
    trainer.critic_warmup=0 \
    "trainer.logger=[console,wandb]" \
    trainer.project_name=lhca_research \
    trainer.experiment_name="$RUN_NAME" \
    trainer.n_gpus_per_node=$N_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=50 \
    trainer.test_freq=25 \
    trainer.total_epochs=150 \
    trainer.max_actor_ckpt_to_keep=2 \
    trainer.default_local_dir="$OUTPUT_DIR/checkpoints" \
    trainer.bypass_mode_skip_old_prob=True \
    trainer.val_before_train=True \
    "$@" 2>&1 | tee -a "$OUTPUT_DIR/train.log"
