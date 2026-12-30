# BabyAI task pools

`train.parquet` (1800 rows) and `val.parquet` (200 rows) list the BabyAI tasks used for
training and validation. The environment reads one field per row,
`extra_info.interaction_kwargs.data_idx`; `task_category` and `babyai_level` label the row.
The remaining columns are not used.

## Task indexing (from AgentGym)

The environment (`../babyai_env.py`) is adapted from AgentGym's `agentenv-babyai`
(https://github.com/WooooDyy/AgentGym, MIT). AgentGym exposes 40 BabyAI levels
(`all_levels`, from `BabyAI-GoToRedBallGrey-v0` to `BabyAI-BossLevelNoUnlock-v0`) and names
a task by one integer:

```
level = all_levels[data_idx % 40 + 1]
seed  = data_idx // 40
```

The level and seed fully determine the grid, the goal and the instruction, so a task pool is
just a list of indices. `../envs.py` uses the same mapping.

AgentGym's own BabyAI data (Hugging Face `AgentGym/AgentTraj-L` and `AgentGym/AgentEval`)
covers 810 training tasks (indices 0–11155) and 90 evaluation tasks (1804–12875). These
indices fall on 18 of the 40 levels (1–11, 19–21, 30, 31, 33, 36): mostly GoTo, with few of
the Open, Unlock and Boss levels. The AgentGym paper (arXiv 2406.04151) states that its
trajectories cover "18 out of all 40 tasks" and that trajectories were filtered by reward or
correctness, but does not say how the 18 were chosen.

## This split

Our preliminary experiments on 18-level AgentGym split showed overfitting, so we created held out parquets for train and test to cover all 40 levels evenly.

| File | Indices | Per level |
|---|---|---|
| `train.parquet` | 0–1799 | 45 tasks (seeds 0–44) |
| `val.parquet` | 1800–1999 | 5 tasks (seeds 45–49) |

`task_category` groups the levels into BabyAI's level families (`LEVEL_TO_CATEGORY` in
`../babyai_env.py`): GoTo 1–11; Open 12–16; Pickup 17, 19–21; Unlock 18, 22–29, 32, 34;
AOD 30; Find Room 31, 33; Boss 35, 37–40; SLoc 36.

The files use the row format of the Prefix_GRPO data tooling
(https://github.com/HappynessI/Prefix_GRPO, Apache-2.0), which is why they carry
`record_uid`, `prefix_*` and similar columns. Every row is a raw task (`variant_label` =
`raw`): there are no replayed prefixes, and those columns are empty or default.
