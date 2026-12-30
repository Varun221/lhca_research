"""
Score every response of a rollout parquet with the LHCA credit adapter on (log h) and off (log pi).

    log h  : response tokens in the adapter's training layout
             [future_prompt | o_final obs or subsequent turns | return_r | prompt_t | response_t]
             (warmup.inputs.tokenize_samples), adapter enabled.
    log pi : the same response tokens in [prompt_t | response_t], adapter disabled.

Both are summed over the response tokens. One row per (trajectory, step); read by
rho_vs_invpi.py and rho_by_action.py.

```sh
python analysis/score_rollouts.py \
    --actor <merged>/actor --adapter <merged>/credit_adapter --input_type o_final \
    --rollouts <gen>/train_rollouts.parquet --out <dumps>/<key>.parquet
```
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from warmup.adapter.fused import fused_log_probs
from warmup.inputs import LhcaCollator, tokenize_samples


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--actor", required=True, help="merged HF actor dir")
    p.add_argument("--adapter", required=True, help="merged PEFT credit_adapter dir")
    p.add_argument("--rollouts", required=True, help="train_rollouts.parquet from warmup/traj_gen")
    p.add_argument("--input_type", required=True, choices=["o_final", "full_traj"])
    p.add_argument("--out", required=True)
    p.add_argument("--max_length", type=int, default=4096, help="lhca_max_length used in training")
    p.add_argument("--max_anchor_chars", type=int, default=2000, help="lhca_max_anchor_chars used in training")
    p.add_argument("--micro_batch", type=int, default=16)
    return p.parse_args()


def build_trajectories(df):
    """One parquet row per trajectory -> {traj_uid: [step dict, ...]} as tokenize_samples expects."""
    trajectories = {}
    for _, row in df.iterrows():
        ep_reward, ep_len = float(row["episode_reward"]), int(row["episode_length"])
        trajectories[int(row["trajectory_idx"])] = [{
            "prompt": s["prompt"],
            "response": s["response"],
            "is_action_valid": bool(s["is_action_valid"]),
            "reward": float(s["reward"]),
            "anchor_obs": s.get("anchor_obs"),
            "global_row_idx": -1,
            "traj_step_idx": j,
            "episode_reward": ep_reward,
            "episode_length": ep_len,
        } for j, s in enumerate(row["steps"])]
    return trajectories


def pi_samples_for(trajectories, sample_keys, tokenizer):
    out = []
    for key in sample_keys:
        step = trajectories[key["traj_uid"]][key["step_idx"]]
        p_ids = tokenizer.encode(step["prompt"].replace("<|endoftext|>", ""), add_special_tokens=False)
        r_ids = tokenizer.encode(step["response"].replace("<|endoftext|>", ""), add_special_tokens=False)
        loss_mask = np.zeros(len(p_ids) + len(r_ids), dtype=bool)
        loss_mask[len(p_ids):] = True
        out.append({"input_ids": torch.tensor(p_ids + r_ids, dtype=torch.long),
                    "loss_mask": torch.from_numpy(loss_mask), "weight": 1.0})
    return out


@torch.no_grad()
def score(model, samples, collator, micro_batch, use_adapter, lm_weight):
    """Summed log-prob over each sample's loss-masked tokens. Samples are batched by length to cut padding."""
    from contextlib import nullcontext
    order = np.argsort([len(s["input_ids"]) for s in samples])
    sums = torch.zeros(len(samples))
    ctx = nullcontext() if use_adapter else model.disable_adapter()
    with ctx:
        for i in range(0, len(order), micro_batch):
            idx = order[i:i + micro_batch]
            batch = collator([samples[j] for j in idx])
            input_ids, attn, labels = (batch[k].cuda() for k in ("input_ids", "attention_mask", "labels"))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hs = model(input_ids=input_ids, attention_mask=attn, use_cache=False,
                           output_hidden_states=True).hidden_states[-1]
            shift_labels = labels[:, 1:]
            pos = shift_labels != -100
            per_tok = torch.zeros(shift_labels.shape, dtype=torch.float32, device=hs.device)
            lp, _ = fused_log_probs(hs[:, :-1][pos], lm_weight, shift_labels[pos], chunk_size=512)
            per_tok[pos] = lp.float()
            sums[torch.as_tensor(idx)] = per_tok.sum(-1).cpu()
    return sums


def main():
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.actor)
    base = AutoModelForCausalLM.from_pretrained(args.actor, torch_dtype=torch.bfloat16,
                                                attn_implementation="flash_attention_2")
    model = PeftModel.from_pretrained(base, args.adapter).cuda().eval()
    lm_weight = model.get_base_model().get_output_embeddings().weight

    df = pd.read_parquet(args.rollouts)
    trajectories = build_trajectories(df)
    samples, sample_keys = tokenize_samples(trajectories, tokenizer, args.input_type, max_length=args.max_length,
                                            max_anchor_chars=args.max_anchor_chars, future_start=0)
    pi_samples = pi_samples_for(trajectories, sample_keys, tokenizer)
    print(f"[data] {len(df)} trajectories, {len(samples)} scored responses ({args.input_type})", flush=True)

    collator = LhcaCollator(pad_token_id=tokenizer.pad_token_id)
    log_h = score(model, samples, collator, args.micro_batch, True, lm_weight)
    print("[score] log h done", flush=True)
    log_pi = score(model, pi_samples, collator, args.micro_batch, False, lm_weight)
    print("[score] log pi done", flush=True)

    resp_len = torch.tensor([int(s["loss_mask"].sum()) for s in samples], dtype=torch.float32)
    log_rho = (log_h - log_pi).clamp(-30.0, 30.0)
    rows = []
    for i, key in enumerate(sample_keys):
        traj = trajectories[key["traj_uid"]]
        step = traj[key["step_idx"]]
        rows.append({
            "traj_uid": key["traj_uid"],
            "step_idx": key["step_idx"],
            "episode_length": step["episode_length"],
            "episode_reward": step["episode_reward"],
            "success": step["episode_reward"] > 0,
            "reward": step["reward"],
            "response": step["response"],
            "anchor_obs": step["anchor_obs"],
            "next_anchor_obs": traj[key["step_idx"] + 1]["anchor_obs"] if key["step_idx"] + 1 < len(traj) else None,
            "log_h": float(log_h[i]),
            "log_pi": float(log_pi[i]),
            "resp_len": int(resp_len[i]),
            "log_rho": float(log_rho[i]),
            "gm_rho": float(torch.exp(log_rho[i] / resp_len[i].clamp(min=1))),
        })
    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out.to_parquet(args.out)
    print(f"[done] {len(out)} rows -> {args.out}; gm_rho median={out.gm_rho.median():.4f}")


if __name__ == "__main__":
    main()
