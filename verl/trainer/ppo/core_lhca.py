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
Core (pure-tensor) functions for LHCA — hindsight credit assignment where the
per-step hindsight score log h(a_t | s_t, future) is produced by a refreshed LoRA
adapter (see fsdp_workers.compute_lhca_log_probs).

    A^LHCA_{i,t} = [A^GRPO_i unless remove_grpo_macro]  +  omega * (Q^H_{i,t} - mu_H) / sigma_H

with the self-normalized hindsight ratio and refined Q-value

    rho_t     = clip( pi_hind(a_t) / mean_k pi_hind(a_k) , C_min, C_max )
    Q^H_{i,t} = rho_{i,t} * gamma^{T-t} * R(tau_i)

Batch layout:
  * each batch row is ONE env step; grouped by `index` (== uid, the GRPO group)
    and `traj_index` (== traj_uid, one trajectory).
  * `pi_hind` (bs,) is built from the adapter's per-step scalar log h; 0.0 marks an
    unscored/invalid row -> neutral ratio 1.0.
  * R(tau_i) for a row == token_level_rewards.sum(-1) of that row (the episode
    reward is placed on every step's last response token by the episode reward
    manager), so it is already per-row.

The GRPO macro is added by default; with remove_grpo_macro=True (ablation, or GiGPO+LHCA
where GiGPO's episode term is the macro) the advantage is omega*micro only.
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
    disable_trajnorm: bool = False,
):
    """Self-normalized hindsight importance ratio rho.

    Args:
        pi_hind: (bs,) hindsight score pi_hind(a_t) per row. 0.0 => unscored.
        traj_index: (bs,) trajectory id per row (traj_uid).
        clip_min, clip_max: ratio clip bounds [C_min, C_max].
        disable_trajnorm: skip the per-trajectory division, so rho carries the ABSOLUTE
            hindsight score instead of a within-trajectory relative one. Changes what rho
            measures rather than merely rescaling it: normalized rho only ever compares
            steps inside one trajectory, whereas un-normalized rho keeps the level
            difference BETWEEN trajectories, which then survives into the advantage (micro
            is group-normalized across the trajectories of a uid, not within one).

    Returns:
        rho: (bs,) clipped ratio. Unscored rows (pi_hind==0) get rho=1.0.
        rho_raw: (bs,) pre-clip ratio (for diagnostics).
    """
    device = pi_hind.device
    rho_raw = torch.ones_like(pi_hind)

    scored = pi_hind != 0
    if disable_trajnorm:
        rho_raw = torch.where(scored, pi_hind, torch.ones_like(pi_hind))
    else:
        for uid in np.unique(traj_index):
            idx = np.where(traj_index == uid)[0]
            idx_t = torch.as_tensor(idx, device=device, dtype=torch.long)
            mask = scored[idx_t]
            if not bool(mask.any()):
                continue
            # per-trajectory mean over SCORED steps == pi_bar (ratio denominator)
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
    """Refined hindsight Q-value Q^H = rho * gamma^{T-t} * R(tau).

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


def compute_lhca_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    traj_index: np.ndarray,
    q_hind: torch.Tensor,
    omega: float = 1.0,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
    do_no_harm: bool = True,
    remove_grpo_macro: bool = False,
):
    """Composite LHCA advantage.

    macro = A^GRPO (dropped when remove_grpo_macro=True); micro =
    (Q^H - mu_H)/sigma_H normalized cross-state within each GRPO group (`index`/uid).

    Args:
        token_level_rewards: (bs, T).
        response_mask: (bs, T).
        index: (bs,) GRPO group id (uid).
        traj_index: (bs,) trajectory id (traj_uid).
        q_hind: (bs,) hindsight Q-value per row (from compute_hindsight_q).
        omega: micro weight.
        do_no_harm: zero out NEGATIVE micro advantage for successful trials (R(tau)>0).
        remove_grpo_macro: drop the plain-GRPO macro advantage, keeping only the micro term.
            omega=0 with the macro off would leave nothing, so that combination is rejected.

    Returns:
        advantages: (bs, T)
        returns: (bs, T)   (== advantages, matching the other estimators)
    """
    # remove_grpo_macro drops the macro term; omega=0 drops the micro term. Both
    # together leave a zero advantage (no learning signal) -> reject the combination.
    if remove_grpo_macro and omega == 0.0:
        raise ValueError("lhca with remove_grpo_macro=True and omega=0 zeros both the macro and micro advantage terms, leaving no learning signal.")

    # --- macro: standard GRPO advantage (bs, T), unless removed ---
    if not remove_grpo_macro:
        macro_adv, _ = compute_grpo_outcome_advantage(
            token_level_rewards=token_level_rewards,
            response_mask=response_mask,
            index=index,
            traj_index=traj_index,
            epsilon=epsilon,
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
    else:
        macro_adv = torch.zeros_like(token_level_rewards)

    if omega == 0:
        return macro_adv, macro_adv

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

    if do_no_harm:
        R = token_level_rewards.sum(dim=-1)
        success = R > 0
        micro = torch.where(success & (micro < 0), torch.zeros_like(micro), micro)

    scores = macro_adv + omega * micro.unsqueeze(-1) * response_mask
    return scores, scores
