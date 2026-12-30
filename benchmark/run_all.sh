#!/usr/bin/env bash
# Runs every (model, future, variant) benchmark on one 8-GPU node; rows append to results.jsonl.
# Usage (from the repo root): bash benchmark/run_all.sh
set -u
B=benchmark
N_GLOBAL=${N_GLOBAL:-2048}
mkdir -p $B/logs

# current: lhca_micro_batch_size / lhca_param_offload as in the training scripts.
declare -A MB=( [1.5b,o_T]=48 [1.5b,tau]=32 [3b,o_T]=8 [3b,tau]=8 [7b,o_T]=4 [7b,tau]=4 )
declare -A OFFLOAD=( [1.5b]=0 [3b]=0 [7b]=1 )
# efficient: gradient checkpointing and packed token budget per micro-batch.
declare -A CKPT=( [1.5b]=${CKPT_1P5B:-1} [3b]=${CKPT_3B:-1} [7b]=${CKPT_7B:-1} )
declare -A TOKENS=( [1.5b]=${TOK_1P5B:-65536} [3b]=${TOK_3B:-65536} [7b]=${TOK_7B:-65536} )

for model in 1.5b 3b 7b; do
  for future in o_T tau; do
    for variant in current efficient efficient_rescore score_only; do
      log=$B/logs/${model}_${future}_${variant}.log
      PYTHONPATH=. torchrun --nproc_per_node=8 $B/bench_lhca.py --model $model --future $future \
        --variant $variant --n_global $N_GLOBAL --mb ${MB[$model,$future]} --param_offload ${OFFLOAD[$model]} \
        --ckpt ${CKPT[$model]} --tokens ${TOKENS[$model]} > $log 2>&1
      rc=$?
      echo "$(date +%T) $model $future $variant exit=$rc $(grep -oE 'iter [0-9]+: .*' $log | tail -1)"
    done
  done
done
