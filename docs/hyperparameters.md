# Hyperparameters

The settings used for the paper runs, as set by `scripts/train.sh` and `scripts/warmup.sh`.
Option names refer to `verl/trainer/config/ppo_trainer.yaml`; `lhca_*` and `istar_*` options
live under `actor_rollout_ref.model`, `hcapo_*`, `istar_{weight,beta,warmup_steps,prime}` and
`gigpo.*` under `algorithm`.

The tables separate the recipe (what the method optimizes) from memory settings (how it fits on
8 GPUs). Memory settings can be changed for other hardware without changing results beyond
numerical noise.

## Shared by all methods

| Setting | Value |
|---|---|
| Actor optimizer | AdamW, lr 1e-6 |
| KL loss | `low_var_kl`, coefficient per environment (below), no KL in reward |
| Invalid-action penalty | 0.1 |
| Rollout temperature | 1.0 |
| Max response length | 512 tokens |
| PPO epochs per step | 1 |
| Old log-probs | taken from the rollout engine (`trainer.bypass_mode_skip_old_prob=True`) |
| Training steps | 150 (reported checkpoint: step 150) |
| Validation / checkpoint | every 25 / 50 steps |

## Per environment

| | ALFWorld | Sokoban | BabyAI |
|---|---|---|---|
| Tasks per step × group size | 16 × 8 | 32 × 16 | 16 × 8 |
| Max turns | 50 | 15 | 20 |
| History length (turns in the prompt) | 2 | 2 | 5 |
| Max prompt length | 2048 | 2048 | 5120 |
| KL coefficient | 0.01 | 0.001 | 0.01 |
| PPO mini-batch | 256 | 256 (GRPO, GiGPO: 128) | 64 |
| PPO clip ratio | 0.2 | 0.2 | 0.2 |
| Validation | 140 in-distribution games, T 0.4 | 64 puzzles, T 0.4 | - |
| Reported evaluation | 134 unseen games (`eval_alfworld.sh`) | 5 × 128 puzzles (`eval_sokoban.sh`) | step-150 validation |

Sokoban uses 5×5 rooms with one box and search depth 30. For BabyAI, we do not tune any parameters and report results after 150 RL steps for all methods.

## Per method

| Method | Settings |
|---|---|
| GRPO | `adv_estimator=grpo` |
| GiGPO | `adv_estimator=gigpo`, `gigpo.mode=mean_norm`, step-advantage weight 1.0, γ 0.95 |
| HCAPO | GRPO + `hcapo_enable`; ρ from log h (`hcapo_rho_source=logh`), T_temp (below), clip [0.6, 1.4], γ 0.95 |
| PRIME | GRPO + `istar_enable`, `istar_prime=True`; full-parameter PRM, lr 1e-6, β 0.05, no warmup |
| iStar | GRPO + `istar_enable`; full-parameter PRM trained with trajectory DPO, lr 1e-6, β 0.05, step weight 1.0, 10 warmup steps |
| LHCA | GRPO + `lhca_enable`; ρ from h/π (`lhca_rho_source=loghpi`), T_temp (below), clip [0.6, 1.4], γ 0.95, ω 1.0, do-no-harm, 10 warmup steps |
| GiGPO+LHCA | GiGPO with `gigpo.mode=mean_std_norm`, plus the LHCA micro term (no GRPO macro term) |

During the warmup steps the credit model is trained but the advantage is plain GRPO.

### LHCA credit adapter

| Setting | Value |
|---|---|
| LoRA | rank 32, α 64, all linear layers |
| Online learning rate | 2e-5 (1.5B, 3B), 1e-5 (7B) |
| Online updates | one optimizer step per adapter micro-batch, every training step |
| Hindsight sequence length | 4096 (BabyAI: 5632 for o_T, 8192 for τ_{>t}) |

Offline warmup (`scripts/warmup.sh`) generates rollouts from the base model at temperature 1.0
(ALFWorld 32 rounds × 16 games × 8, Sokoban 16 × 32 × 16, BabyAI 16 × 16 × 8), then trains the
adapter with lr 2e-4 (cosine to 5e-6, 5% warmup), weight decay 0.1, 2 epochs (ALFWorld 7B o_T:
5). Its max sequence length is 2048 (ALFWorld o_T), 4096 (ALFWorld τ_{>t}, Sokoban o_T, BabyAI
o_T) or 8192 (Sokoban and BabyAI τ_{>t}).

### Hindsight temperature T_temp

| Method | Future | ALFWorld 1.5B / 3B / 7B | Sokoban 1.5B / 3B / 7B | BabyAI 7B |
|---|---|---|---|---|
| HCAPO | o_T, τ_{>t} | 5 / 3 / 3 | 1 / 5 / 5 | 3 |
| LHCA, GiGPO+LHCA | o_T | 5 / 5 / 5 | 5 / 3 / 3 | 3 |
| LHCA, GiGPO+LHCA | τ_{>t} | 3 / 5 / 5 | 3 / 1 / 3 | 3 |

o_T is `o_final` on ALFWorld and Sokoban and `return_r` on BabyAI; τ_{>t} is `full_traj`.

## Memory settings (8 GPUs, A100 40GB or H100)

| Env / model | Rollout TP | PPO micro-batch | Log-prob micro-batch | Actor offload | LHCA micro-batch | LHCA offload |
|---|---|---|---|---|---|---|
| ALFWorld 1.5B | 2 | 8 (LHCA: 16) | 32 | yes (LHCA: no) | 8 | no |
| ALFWorld 3B | 2 | 8 (LHCA: 16) | 16 | yes (LHCA: no) | 8 | no |
| Sokoban 1.5B | 1 | 8 (LHCA, GRPO, GiGPO: 16) | 32 | yes (LHCA, GRPO, GiGPO: no) | 8 | no |
| Sokoban 3B | 1 | 8 (LHCA: 16) | 16 | yes (LHCA, GRPO, GiGPO: no) | 8 | no |
| ALFWorld / Sokoban 7B | 2 | 4 | 4 | yes | 4 | yes |
| BabyAI 7B | 2 | 2 | 8 | yes | 4 (τ_{>t}: 2) | yes |

"LHCA" here covers `lhca`, `gigpo_lhca` and `lhca_bidi`. vLLM uses `gpu_memory_utilization=0.4`; the reference model is always offloaded. The iStar/PRIME
reward model uses micro-batch 4 (BabyAI: 2) and is offloaded.

Fewer GPUs work as long as tasks × group size divides by the GPU count (for example 4 or 2 GPUs,
not 6); set `N_GPUS` and `CUDA_VISIBLE_DEVICES`.
