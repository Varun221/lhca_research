# Copyright 2026 LHCA authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""
Logging metrics for hindsight credit assignment (HCAPO and LHCA): distributions of the
hindsight score pi_hind, the ratio rho (and its pre-clip value), q_hind, the return,
the response length and the GRPO advantage, under one `{prefix}/` namespace. Statistics
are computed on CPU in float64; empty inputs give zeros.
"""

import numpy as np
import torch


def _t(x):
    """To 1-D CPU float64 torch tensor."""
    if isinstance(x, torch.Tensor):
        return x.detach().reshape(-1).to(torch.float64).cpu()
    return torch.as_tensor(np.asarray(x, dtype=np.float64)).reshape(-1)


def _f(x):
    try:
        return float(x)
    except Exception:
        return float("nan")


def _dist(prefix, name, v, pcts=(5, 25, 50, 75, 95), skip=()):
    """mean/std/min/max (+percentiles) for a 1-D tensor. Empty -> zeros.

    `skip` drops stats ("mean"/"std"/"min"/"max") already logged elsewhere.
    """
    out = {}
    if v.numel() == 0:
        for s in ("mean", "std", "min", "max"):
            if s not in skip:
                out[f"{prefix}/{name}_{s}"] = 0.0
        return out
    if "mean" not in skip:
        out[f"{prefix}/{name}_mean"] = _f(v.mean())
    if "std" not in skip:
        out[f"{prefix}/{name}_std"] = _f(v.std(unbiased=False)) if v.numel() > 1 else 0.0
    if "min" not in skip:
        out[f"{prefix}/{name}_min"] = _f(v.min())
    if "max" not in skip:
        out[f"{prefix}/{name}_max"] = _f(v.max())
    if pcts and v.numel() > 1:
        qs = torch.quantile(v, torch.tensor([p / 100.0 for p in pcts], dtype=torch.float64))
        for p, qv in zip(pcts, qs):
            out[f"{prefix}/{name}_p{p:02d}"] = _f(qv)
    return out


def hindsight_diagnostics(
    pi_hind,
    rho,
    rho_raw,
    q_hind,
    batch,
    clip_min=0.6,
    clip_max=1.4,
    prefix="hindsight",
    eps=1e-6,
):
    """Flat dict {name: float} of hindsight metrics; also prints a one-line summary.

    Rows with pi_hind == 0 are unscored and excluded from the rho/q statistics. The
    return, response length and GRPO advantage come from `batch`."""
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage

    m = {}
    p = prefix

    token_level_rewards = batch.batch["token_level_rewards"]
    response_mask = batch.batch["response_mask"]
    index = batch.non_tensor_batch["uid"]
    traj_index = batch.non_tensor_batch["traj_uid"]
    macro_adv = compute_grpo_outcome_advantage(
        token_level_rewards=token_level_rewards, response_mask=response_mask,
        index=index, traj_index=traj_index,
    )[0]

    # ---- coverage, trajectory success, rho / q summary ----
    rho_t = rho.detach() if isinstance(rho, torch.Tensor) else torch.as_tensor(rho)
    rho_raw_t = rho_raw.detach() if isinstance(rho_raw, torch.Tensor) else torch.as_tensor(rho_raw)
    q_t = q_hind.detach() if isinstance(q_hind, torch.Tensor) else torch.as_tensor(q_hind)
    pi_t = pi_hind.detach() if isinstance(pi_hind, torch.Tensor) else torch.as_tensor(pi_hind)
    scored_np = (pi_t != 0).cpu().numpy()
    scored_t = torch.as_tensor(scored_np, device=rho_t.device)
    n_scored = int(scored_np.sum())
    tuid = np.asarray(traj_index)
    n_traj = len(np.unique(tuid))
    n_traj_success = int(sum(bool((token_level_rewards[np.where(tuid == u)[0]].sum(-1) > 0).any())
                             for u in np.unique(tuid)))
    m[f"{p}/frac_scored"] = float(scored_np.mean()) if len(scored_np) else 0.0
    m[f"{p}/num_traj"] = float(n_traj)
    m[f"{p}/num_traj_success"] = float(n_traj_success)
    m[f"{p}/traj_success_rate"] = n_traj_success / max(n_traj, 1)
    if n_scored:
        r_s = rho_t[scored_t]
        q_s = q_t[scored_t]
        m[f"{p}/rho_mean"] = r_s.mean().item()
        m[f"{p}/rho_std"] = r_s.std().item() if n_scored > 1 else 0.0
        m[f"{p}/rho_raw_mean"] = rho_raw_t[scored_t].mean().item()
        m[f"{p}/rho_min"] = r_s.min().item()
        m[f"{p}/rho_max"] = r_s.max().item()
        m[f"{p}/rho_frac_at_clip_min"] = (rho_raw_t[scored_t] <= clip_min).float().mean().item()
        m[f"{p}/rho_frac_at_clip_max"] = (rho_raw_t[scored_t] >= clip_max).float().mean().item()
        m[f"{p}/q_scored_mean"] = q_s.mean().item()
        m[f"{p}/q_scored_std"] = q_s.std().item() if n_scored > 1 else 0.0
        m[f"{p}/pi_hind_mean"] = pi_t[scored_t].mean().item()
    m[f"{p}/q_mean"] = q_t.mean().item()
    print(f"[HINDSIGHT] traj_success={n_traj_success}/{n_traj} frac_scored={m[f'{p}/frac_scored']:.3f} "
          f"rho_mean={m.get(f'{p}/rho_mean', 1.0):.4f} q_mean={m[f'{p}/q_mean']:.4f}")

    # ---- per-row float64 copies for the distributions ----
    pi_hind = _t(pi_hind)
    rho = _t(rho)
    rho_raw = _t(rho_raw)
    R = _t(token_level_rewards.sum(dim=-1) if token_level_rewards.dim() > 1 else token_level_rewards)
    L = _t(response_mask.sum(dim=-1))       # response length |a_t|
    macro = _t(macro_adv.sum(dim=-1))       # GRPO advantage per row
    bs = R.numel()
    sc = torch.from_numpy(scored_np)
    m[f"{p}/n_rows"] = float(bs)
    m[f"{p}/n_scored"] = float(n_scored)
    m[f"{p}/n_groups"] = float(len(np.unique(np.asarray(index))))

    rho_s = rho[sc]
    rho_raw_s = rho_raw[sc]
    pi_s = pi_hind[sc]
    R_s = R[sc]

    # ---- rho distribution and clip activity (scored rows) ----
    m.update(_dist(p, "rho", rho_s, skip=("mean", "std", "min", "max")))
    m.update(_dist(p, "rho_raw", rho_raw_s, skip=("mean",)))
    m.update(_dist(p, "pi_hind", pi_s, skip=("mean",)))
    if n_scored:
        m[f"{p}/rho_frac_outside_clip"] = _f(
            ((rho_raw_s < clip_min) | (rho_raw_s > clip_max)).to(torch.float64).mean())
        m[f"{p}/rho_frac_below_1"] = _f((rho_raw_s < 1.0).to(torch.float64).mean())
        m[f"{p}/rho_frac_above_1"] = _f((rho_raw_s > 1.0).to(torch.float64).mean())
        log_rho = torch.log(rho_raw_s.clamp(min=eps))
        m[f"{p}/log_rho_mean"] = _f(log_rho.mean())
        m[f"{p}/log_rho_std"] = _f(log_rho.std(unbiased=False)) if n_scored > 1 else 0.0

    # ---- return and response length ----
    m[f"{p}/R_mean"] = _f(R.mean()) if bs else 0.0
    m[f"{p}/R_std"] = _f(R.std(unbiased=False)) if bs > 1 else 0.0
    m[f"{p}/R_frac_positive"] = _f((R > 0).to(torch.float64).mean()) if bs else 0.0
    m[f"{p}/R_scored_mean"] = _f(R_s.mean()) if n_scored else 0.0
    m.update(_dist(p, "resp_len", L, pcts=(50, 95)))

    # ---- GRPO advantage ----
    m.update(_dist(p, "macro_adv", macro, pcts=(5, 50, 95)))

    return m
