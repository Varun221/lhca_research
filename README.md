# Learned Hindsight Credit Assignment for Long-Horizon LLM Agents

[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b.svg)](https://arxiv.org/abs/2612.09361)

Sparse outcome rewards make it hard to tell which actions actually mattered, and training on them directly risks treating pivotal actions and irrelevant ones alike. Existing work has approached this issue through both prospective credit estimation and hindsight prompting. We take a complementary approach: instead of prompting for feedback, we explicitly learn it. We ask: Given the outcome and the state, how likely was the action that was taken? Comparing this to current policy likelihood provides a fine-grained attribution of each action to the realized future, letting us amplify or suppress its share of reward accordingly. We train a lightweight parameter-efficient estimator of this hindsight conditional, avoiding repeated prompting and reliance on instruction following. We integrate the resulting action-level attribution into the GRPO policy-gradient objective to construct our method, Learned Hindsight Credit Assignment (LHCA). Across ALFWorld, Sokoban and BabyAI with 1.5B, 3B and 7B models, LHCA beats outcome-based GRPO in over 80\% of pairwise seed comparisons, foresight methods in 88\% or more, and prompted hindsight in about 70\%. Combining LHCA with a state-matching-based approach attains the best mean success in every ALFWorld and Sokoban setting at 3B and 7B, showing that the two signals are complementary and highlighting the value of explicitly learning hindsight attribution.


The repository also contains the baselines from the paper, run with the same training stack: GRPO, GiGPO, HCAPO, PRIME and iStar.

It is built on [verl-agent](https://github.com/langfengQ/verl-agent) (itself built on
[veRL](https://github.com/volcengine/verl)). The environments are ALFWorld, Sokoban and
BabyAI.

## Install

```sh
conda create -y -n lhca python=3.10 openjdk=11 mkl faiss-cpu
conda activate lhca
bash install.sh
```

`install.sh` installs the pinned dependencies (`requirements.txt`), flash-attn, vLLM 0.8.2
and this repo. It also downloads the ALFWorld game files to `~/.cache/alfworld`. Training
uses one node with 8 GPUs (A100 40GB or H100).

## Quickstart

```sh
# 1. RL with LHCA
bash scripts/train.sh alfworld 1.5b lhca o_final

# 2. evaluate the step-150 checkpoint on the unseen (and seen) ALFWorld tasks
CKPT=runs/alfworld/<run>/checkpoints/global_step_150 RUN_NAME=<run> MODEL=1p5b \
    bash scripts/eval/eval_alfworld.sh
```

The baselines run the same way:

```sh
bash scripts/train.sh sokoban 3b grpo
bash scripts/train.sh sokoban 3b hcapo full_traj
```

### LHCA with a warm adapter

You can also start LHCA from a warm adapter, by training offline on rollouts of the base policy.

```sh
# 1. rollouts from the base model + offline adapter training (prints the adapter dir)
bash scripts/warmup.sh alfworld 1.5b o_final

# 2. RL with LHCA from that adapter
ADAPTER=runs/warmup/adapters/alfworld_1.5b_o_final/<run>/final \
    bash scripts/train.sh alfworld 1.5b lhca o_final
```

## Running the paper settings

`scripts/train.sh ENV MODEL METHOD [FUTURE]` runs one setting with the paper's
hyperparameters. `SEED=<n>` sets the seed; the paper uses seeds 0–4 (0–2 on BabyAI). Extra
arguments are passed to `verl.trainer.main_ppo` as hydra overrides.
All settings, and which of them only control memory use, are listed in
[`docs/hyperparameters.md`](docs/hyperparameters.md).

| ENV | MODEL |
|---|---|
| `alfworld`, `sokoban` | `1.5b`, `3b`, `7b` |
| `babyai` | `7b` |

| METHOD | Paper row | FUTURE |
|---|---|---|
| `grpo` | GRPO | – |
| `gigpo` | GiGPO | – |
| `prime` | PRIME | – |
| `istar` | iStar | – |
| `hcapo` | HCAPO | required |
| `lhca` | LHCA | required; optional `ADAPTER` |
| `gigpo_lhca` | GiGPO+LHCA | required; optional `ADAPTER` |
| `lhca_bidi` | LHCA-BIDI (appendix) | required; optional bidi `ADAPTER` |

The paper's future statistic o_T is `o_final` on ALFWorld and Sokoban and `return_r` on
BabyAI. τ_{>t} is `full_traj` everywhere. A warm adapter must be trained with the same
ENV, MODEL and FUTURE as the run.

Evaluation follows the paper:

- **ALFWorld:** `scripts/eval/eval_alfworld.sh` on the step-150 checkpoint. The reported
  number is the unseen (out-of-distribution) split, 134 games.
- **Sokoban:** `scripts/eval/eval_sokoban.sh`, the mean over 5 × 128 random 5×5 puzzles.
- **BabyAI:** the in-training validation at step 150 (`val/success_rate/all`, 200 held-out
  tasks).

### Expected results

Success rate (%), mean over 5 seeds (3 on BabyAI) ± 95% CI half-width, from the paper.

| Method | ALFWorld 1.5B | 3B | 7B | Sokoban 1.5B | 3B | 7B | BabyAI 7B |
|---|---|---|---|---|---|---|---|
| GRPO | 66.5 ± 7.9 | 73.1 ± 4.1 | 80.1 ± 4.8 | 41.2 ± 3.7 | 33.8 ± 18.2 | 55.9 ± 21.6 | 34.3 ± 13.7 |
| PRIME | 26.1 ± 12.2 | 46.3 ± 1.5 | 65.1 ± 11.2 | 26.0 ± 14.4 | 38.9 ± 7.9 | 44.6 ± 23.9 | 28.5 ± 1.2 |
| iStar | 1.8 ± 3.3 | 26.3 ± 8.3 | 38.1 ± 11.2 | 29.1 ± 3.4 | 28.8 ± 15.1 | 33.6 ± 11.4 | 3.7 ± 15.7 |
| GiGPO | 84.0 ± 9.5 | 86.9 ± 3.8 | 83.9 ± 11.2 | 43.0 ± 4.4 | 44.0 ± 5.4 | 57.2 ± 26.2 | 34.7 ± 17.6 |
| HCAPO (o_T) | 88.0 ± 4.0 | 84.6 ± 2.2 | 84.6 ± 4.4 | 45.1 ± 6.9 | 38.9 ± 6.6 | 32.3 ± 21.8 | 35.5 ± 5.0 |
| HCAPO (τ_{>t}) | 86.6 ± 4.7 | 87.2 ± 3.9 | 87.2 ± 4.5 | 42.1 ± 5.5 | 41.8 ± 4.1 | 38.5 ± 13.6 | 33.2 ± 9.6 |
| LHCA (o_T) | 87.0 ± 7.3 | 84.3 ± 1.9 | 87.6 ± 3.6 | 42.7 ± 8.8 | 46.1 ± 5.6 | 52.7 ± 14.4 | 40.3 ± 4.7 |
| LHCA (τ_{>t}) | 86.9 ± 4.6 | 85.8 ± 4.1 | 87.9 ± 2.4 | 47.8 ± 9.0 | 45.0 ± 13.3 | 50.0 ± 8.3 | 39.5 ± 5.0 |
| GiGPO+LHCA (o_T) | 84.3 ± 4.0 | 91.8 ± 1.8 | 88.8 ± 4.5 | 44.5 ± 5.3 | 46.7 ± 9.4 | 63.5 ± 8.8 | |
| GiGPO+LHCA (τ_{>t}) | 87.6 ± 3.4 | 88.8 ± 3.1 | 90.6 ± 2.2 | 42.7 ± 6.1 | 53.5 ± 10.4 | 62.5 ± 10.2 | |

Single runs vary a lot at this scale (see the paper's variance analysis). Compare methods
over seeds, for example with `analysis/prob_improvement.py`.

The LoRA settings (rank 32, α 64, all linear layers) are defaults in
`warmup/adapter/configs/train_0.yaml` and `ppo_trainer.yaml` (`lhca_lora_*`, `lhca_target_modules`).
To change them, override both together; training refuses a warm adapter whose LoRA tensors
don't match.

### Ablations

Ablations are config overrides on top of `lhca` (the paper's ablations use 1.5B, ALFWorld
with `o_final` and Sokoban with `full_traj`). Prefix every key with
`actor_rollout_ref.model.`:

| Ablation | Override |
|---|---|
| ρ = 1 (uniform credit) | `lhca_clip_min=1.0 lhca_clip_max=1.0` |
| ρ shuffled within a trajectory | `lhca_rho_shufflecredit=True` |
| no GRPO macro term | `lhca_remove_grpo_macro=True` |
| no do-no-harm | `lhca_do_no_harm=False` |
| γ = 1 | `lhca_gamma=1.0` |
| no trajectory normalization | `lhca_disable_trajnorm=True` |
| h instead of h/π | `lhca_rho_source=logh` |
| T_temp sweep | `lhca_temp=1.0` (or 3.0, 5.0) |

The "theory-closest" variant combines no macro, no do-no-harm, γ = 1 and no trajectory
normalization, with `lhca_temp=1.0`. For example:

```sh
ADAPTER=... bash scripts/train.sh alfworld 1.5b lhca o_final \
    actor_rollout_ref.model.lhca_clip_min=1.0 actor_rollout_ref.model.lhca_clip_max=1.0
```

### LHCA-BIDI

The bidirectional variant from the appendix places the future after the action:
[prompt_t | response_t | future]. A block attention mask
(`warmup/inputs_bidi.py:build_block_mask`) lets the state and action attend causally
within the trajectory and to every future token. The future attends only to itself, so no
information about a_t reaches its own next-token targets. The adapter runs with
`flex_attention`, and `actor_rollout_ref.model.lhca_bidi=True` selects this layout.

```sh
bash scripts/warmup.sh alfworld 1.5b o_final bidi
ADAPTER=runs/warmup/adapters/alfworld_1.5b_o_final_bidi/<run>/final \
    bash scripts/train.sh alfworld 1.5b lhca_bidi o_final
```

The temperatures and other hyperparameters are the same as for LHCA.
`python tests/test_bidi_mask.py` checks the mask on CPU, including that no response token
can reach its own label through any number of layers.

## Ensuring reproducibility

We list down the sources of randomness in training and how it is seeded:

| What | Where | Seeded from |
|---|---|---|
| Environment tasks (ALFWorld games, Sokoban rooms, BabyAI task order); validation envs use `env.seed + 1000` | `agent_system/environments/env_manager.py`, `env_package/*/envs.py` | `env.seed` |
| Group and trajectory ids (`uid`, `traj_uid`) | `agent_system/multi_turn_rollout/rollout_loop.py` | `env.seed`, training step, train/val, dynamic-sampling try |
| vLLM sampling: one seed per request | `rollout_loop.py` → `verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py` | the same key plus turn and env index |
| Rows dropped or duplicated to make the batch divisible by the GPU count | `agent_system/multi_turn_rollout/utils.py` (`adjust_batch`) | `env.seed`, batch size |
| Python `random`, NumPy and torch in every training worker | `verl/workers/fsdp_workers.py` | 0 |
| String hashing in every Ray worker (`PYTHONHASHSEED=0`) | `verl/trainer/constants_ppo.py` | fixed |
| Offline warmup: trajectory generation rounds; adapter training | `warmup/traj_gen/`, `warmup/adapter/trainer.py` | `--seed` per round; `seed` + rank |

Additional settings to remove the remaining nondeterminism,
- `FLASH_ATTENTION_DETERMINISTIC=1`: flash-attention's backward pass is otherwise
  nondeterministic (set for every Ray worker in `verl/trainer/constants_ppo.py`).
- vLLM prefix caching off: with it on, a request's result depends on which prefixes other
  requests left in the cache (`vllm_rollout_spmd.py`).

## Repository layout

| Path | Contents |
|---|---|
| `scripts/train.sh`, `scripts/warmup.sh`, `scripts/eval/` | entry points for all paper runs |
| `verl/trainer/ppo/core_lhca.py` | hindsight ratio, trajectory normalization, Q^H, LHCA advantage |
| `verl/workers/fsdp_workers.py` | `compute_lhca_log_probs` (online adapter refresh and scoring), `update_and_score_istar` |
| `verl/trainer/ppo/ray_trainer.py` | credit-assignment passes and advantage routing in the training loop |
| `verl/trainer/ppo/core_hcapo.py`, `verl/workers/hcapo_online.py` | HCAPO |
| `verl/trainer/ppo/core_istar.py` | iStar and PRIME advantages |
| `verl/trainer/config/ppo_trainer.yaml` | all `lhca_*`, `hcapo_*` and `istar_*` options with defaults |
| `warmup/inputs.py` | hindsight input sequences, shared by online training and offline warmup |
| `warmup/traj_gen/`, `warmup/adapter/` | base-model rollouts and offline adapter training |
| `warmup/inputs_bidi.py`, `warmup/adapter_bidi/` | LHCA-BIDI sequences, block mask and offline adapter training |
| `agent_system/` | environments (ALFWorld, Sokoban, BabyAI) and the multi-turn rollout loop |
| `analysis/` | ρ vs 1/π check, ρ by ALFWorld action type, probability of improvement |
| `benchmark/` | credit-pass step-time benchmark, including the faster credit-pass implementation |
| `scripts/model_merger.py`, `scripts/credit_adapter_merger.py` | FSDP checkpoint → HF model / PEFT adapter |

## Analysis

`analysis/score_rollouts.py` scores rollouts of a trained checkpoint with its adapter on
(log h) and off (log π). To get there:

1. Merge the actor and the adapter with `scripts/model_merger.py` and
   `scripts/credit_adapter_merger.py`.
2. Generate rollouts with `warmup/traj_gen/run_<env>.sh`, setting `MODEL_PATH` to the
   merged actor.

The scored parquet then feeds:

- `analysis/rho_vs_invpi.py`: checks that the response-level ρ does not collapse to 1/π.
- `analysis/rho_by_action.py`: ρ by ALFWorld action type.

## Step-time benchmark

`benchmark/bench_lhca.py` times the credit pass on dummy data for each model size and
future. It compares four variants:

- `current`: the implementation used for training;
- `efficient`: the adapter on the policy's GPU-resident weights, packed sequences, and
  scoring from the update forward;
- `efficient_rescore`;
- `score_only`: HCAPO-style scoring cost.

`bash benchmark/run_all.sh` runs every combination on one 8-GPU node.

## Citation

```bibtex
@article{yerram2026lhca,
  title   = {Learned Hindsight Credit Assignment for Long-Horizon {LLM} Agents},
  author  = {Yerram, Varun and Gupta, Gaurav and Kong, Jerry and Awasthi, Abhijeet and
             Huan, Luke and Sadagopan, Narayanan},
  journal = {arXiv preprint arXiv:2612.09361},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.09361}
}
```

## Acknowledgements

This code builds on [verl-agent](https://github.com/langfengQ/verl-agent) and
[veRL](https://github.com/volcengine/verl). The BabyAI text environment is adapted from
[AgentGym](https://github.com/WooooDyy/AgentGym). ALFWorld and Sokoban come from
[ALFWorld](https://github.com/alfworld/alfworld) and
[gym-sokoban](https://github.com/mpSchrader/gym-sokoban).

## License

Apache-2.0, see `LICENSE` and `Notice.txt`.
