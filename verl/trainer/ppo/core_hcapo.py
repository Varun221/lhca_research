# Copyright 2026 LHCA authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Core (pure-tensor) functions for HCAPO — Hindsight Credit Assignment Policy
Optimization (arXiv 2603.08754).

    A^HCAPO_{i,t} = A^GRPO_i  +  omega * (Q^H_{i,t} - mu_H) / sigma_H

where the micro (hindsight) term uses the self-normalized hindsight ratio

    rho_t     = clip( pi_hind(a_t) / mean_k pi_hind(a_k) , C_min, C_max )   (Eq. 7)
    Q^H_{i,t} = rho_{i,t} * gamma^{T-t} * R(tau_i)                          (Eq. 5)

Batch layout:
  * each batch row is ONE env step; grouped by `index` (== uid, the GRPO group)
    and `traj_index` (== traj_uid, one trajectory).
  * `pi_hind` (bs,) is produced by the hindsight scoring forward pass in the
    trainer (policy model conditioned on the injected final state). A value of
    0.0 marks an unscored/invalid row -> neutral ratio 1.0.
  * R(tau_i) for a row == token_level_rewards.sum(-1) of that row (the episode
    reward is placed on every step's last response token by the episode reward
    manager), so it is already per-row.
"""

import numpy as np
import torch

from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage


def compute_hindsight_ratios(
    pi_hind: torch.Tensor,
    traj_index: np.ndarray,
    clip_min: float = 0.8,
    clip_max: float = 1.2,
    epsilon: float = 1e-6,
):
    """Self-normalized hindsight importance ratio rho (Eq. 7).

    Args:
        pi_hind: (bs,) hindsight score pi_hind(a_t) per row (Eq. 6). 0.0 => unscored.
        traj_index: (bs,) trajectory id per row (traj_uid).
        clip_min, clip_max: ratio clip bounds [C_min, C_max].

    Returns:
        rho: (bs,) clipped ratio. Unscored rows (pi_hind==0) get rho=1.0.
        rho_raw: (bs,) pre-clip ratio (for diagnostics).
    """
    device = pi_hind.device
    rho_raw = torch.ones_like(pi_hind)

    scored = pi_hind != 0
    for uid in np.unique(traj_index):
        idx = np.where(traj_index == uid)[0]
        idx_t = torch.as_tensor(idx, device=device, dtype=torch.long)
        mask = scored[idx_t]
        if not bool(mask.any()):
            continue
        # per-trajectory mean over SCORED steps == pi_bar (Eq. 7 denominator)
        pi_bar = pi_hind[idx_t][mask].mean()
        rho_raw[idx_t[mask]] = pi_hind[idx_t][mask] / (pi_bar + epsilon)

    rho = rho_raw.clamp(min=clip_min, max=clip_max)
    # unscored rows stay exactly 1.0 (rho_raw init) and clip keeps them (1 in-range)
    rho = torch.where(scored, rho, torch.ones_like(rho))
    return rho, rho_raw


def compute_hindsight_q(
    rho: torch.Tensor,
    token_level_rewards: torch.Tensor,
    traj_index: np.ndarray,
    traj_step_idx: np.ndarray,
    gamma: float = 0.95,
):
    """Refined hindsight Q-value Q^H = rho * gamma^{T-t} * R(tau) (Eq. 5).

    Args:
        rho: (bs,) hindsight ratio.
        token_level_rewards: (bs, T) sparse outcome reward; row sum == R(tau).
        traj_index: (bs,) trajectory id.
        traj_step_idx: (bs,) 0-based within-trajectory step index.
        gamma: discount for gamma^{T-t}.

    Returns:
        q: (bs,) Q^H per row.
    """
    device = rho.device
    R = token_level_rewards.sum(dim=-1)  # (bs,) per-row episode return R(tau)
    step_idx = torch.as_tensor(np.asarray(traj_step_idx, dtype=np.int64), device=device)

    # gamma^{T-t}: exponent = (last step index in this traj) - (this step index)
    exponent = torch.zeros_like(step_idx)
    for uid in np.unique(traj_index):
        idx = np.where(traj_index == uid)[0]
        idx_t = torch.as_tensor(idx, device=device, dtype=torch.long)
        last = step_idx[idx_t].max()
        exponent[idx_t] = last - step_idx[idx_t]

    discount = torch.as_tensor(float(gamma), device=device) ** exponent.to(rho.dtype)
    q = rho * discount * R

    return q


def compute_hcapo_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    traj_index: np.ndarray,
    q_hind: torch.Tensor,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
):
    """Composite HCAPO advantage (Eq. 8/10): A = A^GRPO + micro.

    micro = (Q^H - mu_H)/sigma_H normalized cross-state within each GRPO group
    (`index`/uid), with negative micro advantages of successful trials (R(tau)>0)
    zeroed (do-no-harm, §4.3 protective mask).

    Args:
        token_level_rewards: (bs, T).
        response_mask: (bs, T).
        index: (bs,) GRPO group id (uid).
        traj_index: (bs,) trajectory id (traj_uid).
        q_hind: (bs,) hindsight Q-value per row (from compute_hindsight_q).

    Returns:
        advantages: (bs, T)
        returns: (bs, T)   (== advantages, matching the other estimators)
    """
    # --- macro: standard GRPO advantage (bs, T) ---
    macro_adv, _ = compute_grpo_outcome_advantage(
        token_level_rewards=token_level_rewards,
        response_mask=response_mask,
        index=index,
        traj_index=traj_index,
        epsilon=epsilon,
        norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
    )

    # --- micro: cross-state group-normalized Q^H (scalar per row) ---
    device = q_hind.device
    micro = torch.zeros_like(q_hind)
    with torch.no_grad():
        for uid in np.unique(index):
            idx = np.where(index == uid)[0]
            idx_t = torch.as_tensor(idx, device=device, dtype=torch.long)
            vals = q_hind[idx_t]
            mu = vals.mean()
            if norm_adv_by_std_in_grpo:
                sigma = vals.std()
                micro[idx_t] = (vals - mu) / (sigma + epsilon)
            else:
                micro[idx_t] = vals - mu

    success = token_level_rewards.sum(dim=-1) > 0
    micro = torch.where(success & (micro < 0), torch.zeros_like(micro), micro)

    # Default weight = 1.0
    scores = macro_adv + micro.unsqueeze(-1) * response_mask
    return scores, scores
