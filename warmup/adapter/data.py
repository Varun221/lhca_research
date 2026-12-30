"""
Offline LHCA adapter-training dataset.

The token stream and collator come from
`warmup/inputs.py` — the SAME module the online rollout
worker imports. That is the point: an adapter trained here is guaranteed to see the exact
byte sequence it will be queried on online, because there is only one implementation. This
file is only the offline wrapper: parquet loading, trajectory filtering, and the per-sample
weight.

The sequence is a plain CAUSAL stream [ future_prompt | future | prompt_t | response_t ]
(no custom mask). A per-input-type header (future_prompt) leads, and a compact return
summary `return_r` (success + reward + #turns) is ALWAYS part of the future and NEVER
truncated. The input type selects what precedes return_r inside the future:

    lhca_input_type = "return_r"   future = return_r only
    lhca_input_type = "o_final"    future = final-state observation + return_r
    lhca_input_type = "full_traj"  future = the actual subsequent turns + return_r

Loss is CE on response_t tokens only (the final block).

Input parquet schema (from warmup/traj_gen/generate_trajectories_<env>.py):
  row: {trajectory_idx, traj_uid, episode_reward, episode_length, success, steps}
  steps[i]: {prompt, response, anchor_obs, reward, is_action_valid, ...}
`anchor_obs` is required for o_final; return_r / full_traj also work on older parquets
that predate that field.
"""

import torch
from torch.utils.data import Dataset

from warmup.inputs import (
    FUTURE_PROMPT,
    INPUT_TYPES,
    LhcaCollator,
    build_full_traj_sequence,
    build_o_final_sequence,
    build_o_final_text,
    build_return_r_sequence,
    build_return_r_text,
    strip_pad,
)
from warmup.adapter.utils import (
    compute_traj_weight,
    filter_trajectories,
    read_parquet_nested,
)


class LhcaDataset(Dataset):
    """One sample per valid (trajectory, step), for any input type.

    Emits exactly what the shared LhcaCollator expects:
      input_ids (LongTensor), loss_mask (BoolTensor), weight (float)
    """

    def __init__(self, parquet_paths: list[str], tokenizer, lhca_input_type: str,
                 max_length: int = 8192, len15_cap: float | None = None,
                 traj_loss_reweight: float | None = None,
                 max_anchor_chars: int = 2000, future_start: int = 0):
        assert lhca_input_type in INPUT_TYPES, \
            f"lhca_input_type must be one of {INPUT_TYPES}, got {lhca_input_type!r}"

        self.tokenizer = tokenizer
        self.lhca_input_type = lhca_input_type
        self.max_length = max_length
        self.max_anchor_chars = max_anchor_chars
        self.future_start = future_start

        # Per-input-type header (future_prompt), encoded once for the whole dataset.
        self.header_ids = tokenizer.encode(FUTURE_PROMPT[lhca_input_type], add_special_tokens=False)

        # (steps, step_idx, return_r_ids, o_final_ids_or_None, weight)
        self.samples = []
        for path in parquet_paths:
            df = read_parquet_nested(path)
            df = filter_trajectories(df, len15_cap=len15_cap)
            for _, row in df.iterrows():
                steps = row["steps"]
                if len(steps) == 0:
                    continue
                episode_reward = float(row.get("episode_reward", 0.0))
                episode_length = int(row.get("episode_length", len(steps)))
                success = bool(row.get("success", episode_reward > 0))
                weight = compute_traj_weight(episode_length, traj_loss_reweight)

                # Trajectory-level future pieces: build + encode ONCE, share across steps.
                # return_r is always appended; o_final's obs only for that input type.
                return_r_ids = tokenizer.encode(
                    build_return_r_text(success, episode_reward, episode_length),
                    add_special_tokens=False,
                )
                o_final_ids = None
                if lhca_input_type == "o_final":
                    o_final_ids = tokenizer.encode(
                        build_o_final_text(steps[-1].get("anchor_obs", None),
                                           max_anchor_chars=max_anchor_chars),
                        add_special_tokens=False,
                    )

                for t in range(len(steps)):
                    if not steps[t].get("is_action_valid", True):
                        continue
                    # Drop steps whose prompt alone fills the window — no room for a response.
                    prefix_len = len(tokenizer.encode(strip_pad(steps[t]["prompt"]),
                                                      add_special_tokens=False))
                    if prefix_len < max_length:
                        self.samples.append((steps, t, return_r_ids, o_final_ids, weight))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        steps, step_idx, return_r_ids, o_final_ids, weight = self.samples[idx]

        if self.lhca_input_type == "return_r":
            input_ids, loss_mask = build_return_r_sequence(
                steps, step_idx, tokenizer=self.tokenizer,
                header_ids=self.header_ids, return_r_ids=return_r_ids,
                max_length=self.max_length,
            )
        elif self.lhca_input_type == "o_final":
            input_ids, loss_mask = build_o_final_sequence(
                steps, step_idx, tokenizer=self.tokenizer,
                header_ids=self.header_ids, o_final_ids=o_final_ids,
                return_r_ids=return_r_ids, max_length=self.max_length,
            )
        else:  # full_traj
            input_ids, loss_mask, _ = build_full_traj_sequence(
                steps, step_idx, tokenizer=self.tokenizer, header_ids=self.header_ids,
                return_r_ids=return_r_ids, max_length=self.max_length,
                future_start=self.future_start, max_anchor_chars=self.max_anchor_chars,
            )

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "loss_mask": torch.from_numpy(loss_mask),
            "weight": weight,
        }

