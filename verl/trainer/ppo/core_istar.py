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
Core (pure-tensor) advantage combine for iStar (Liu et al., "Agentic Reinforcement
Learning with Implicit Step Rewards", ICLR 2026, Eq.5). The implicit step reward
r_t = beta*(log pi_phi(a_t) - log pi_theta_old(a_t)) is produced by the implicit PRM
(fsdp_workers.update_and_score_istar) and placed on the batch as `step_rewards`; this
module normalizes it group-relative and combines it with the episode reward:

    A = A_E  +  step_advantage_w * A_S

A_E is the GRPO episode advantage (outcome return, group-normalized); A_S is the step
reward group-normalized the same way. Each batch row is ONE env step (grouped by
`index`==uid and `traj_index`==traj_uid), so the episode/step normalization uses the
cross-step group statistics of gigpo/core_algos.

The step term carries no outcome reward R(tau); the episode term (GRPO) carries it.

PRIME (Cui et al., "Process Reinforcement through Implicit Rewards", 2025), turn level,
reuses the same implicit PRM and step reward r_t but differs in two places:
  * PRM loss: class-balanced per-step binary cross-entropy BCE(sigma(q_t), y), y = the
    episode-success label of the step's trajectory (ce_reward_grads), instead of trajectory
    DPO. q_t is length-normalized (per-token mean log-ratio times the batch mean response
    length) so the reward carries no incentive to shorten or lengthen actions.
  * Advantage: r_t is merged into the outcome reward before the GRPO group normalization,
    A = GRPO(R(tau) + step_advantage_w * r_t) (compute_prime_grpo_advantage).
"""

import numpy as np
import torch
import torch.nn.functional as F

from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage


def eto_reward_grads(traj_reward, uid_of_traj, success_of_traj, device):
    """Multi-turn DPO (eto) loss over within-group (success, failure) trajectory pairs, and its gradient w.r.t. each trajectory's scalar reward.

    Optimization trick: 
    R_tau = beta * sum_t (log pi_phi - old_lp)
    L = mean_{(p,n) pairs} -log sigma(R_p - R_n)
    s_i = \sum_{tokens in ith action} log pi_phi

    ∂L/∂phi = \sum_i ∂s_i / ∂phi x  ∂L/∂s_i
    the sum is over all actions of a group, and the first term requires us to store grads for the full group, which is hard to do across shards. We split the terms and compute separately.

    ∂L/∂s_i = ∂L/∂R_τ(i) x ∂R_τ(i)/∂s_i
    R_τ = β · [(s_1 - old_1) + (s_2 - old_2) + (s_3 - old_3)]
    => ∂R_τ/∂s_2 = β

    We can compute only the ∂L/∂R_τ(i) terms and then use it get the final gradient.

          ∂s/∂φ          β          g = ∂L/∂R

        ┌───────► s_1 ───────► R_1 ───────┐
        │                                 │
   φ ───┼───────► s_2 ───────► R_2 ───────┼───► L
        │                                 │
        └───────► s_3 ───────► R_3 ───────┘

        |── pass B ──|── by hand ──|── pass A ──|
         (per shard)   (times β)   (this function)

    Args:
        traj_reward: dict tid -> float R_tau (detached scalar reward per trajectory).
        uid_of_traj: dict tid -> group id (uid).
        success_of_traj: dict tid -> bool outcome-success label.
        device: torch device for the scalar graph.

    Returns:
        g_tau: dict tid -> float dL/dR_tau (0.0 for trajectories in no pair).
        loss_val: float mean pair loss (0.0 if no pair exists).
        num_pairs: int number of (pos, neg) pairs.
    """
    g_tau = {tid: 0.0 for tid in traj_reward}
    groups = {}
    for tid, gid in uid_of_traj.items():
        groups.setdefault(gid, []).append(tid)
    pairs = []
    for tids in groups.values():
        pos = [t for t in tids if success_of_traj[t]]
        neg = [t for t in tids if not success_of_traj[t]]
        pairs.extend((p, n) for p in pos for n in neg)
    if not pairs:
        return g_tau, 0.0, 0

    R_leaf = {tid: torch.tensor(r, device=device, requires_grad=True)
              for tid, r in traj_reward.items()}
    loss = torch.stack([-F.logsigmoid(R_leaf[p] - R_leaf[n]) for p, n in pairs]).mean()
    loss.backward()
    for tid in traj_reward:
        g = R_leaf[tid].grad
        g_tau[tid] = float(g.item()) if g is not None else 0.0
    return g_tau, float(loss.item()), len(pairs)


def ce_reward_grads(q_row, success_row, n_global, n_pos_global):
    """PRIME implicit-PRM loss (turn level, class-balanced) and its gradient w.r.t. each
    step's reward.

    L = (1/N) sum_rows w_row * BCE(sigma(q_row), y_row), with y_row the 0/1 episode-success
    label of the row's trajectory and w_row = N / (2 * N_y) for the row's class y, so
    successes and failures contribute equally whatever the success rate. The gradient has the closed form dL/dq_row = w_row * (sigma(q_row) - y_row) / N; the caller chains it through dq_row/ds_row into the same micro-batched surrogate used for eto_reward_grads. Every row carries a label, so there is no pairing and the only cross-rank quantities are the global row and positive counts.

    Args:
        q_row: (bs,) detached implicit step reward on this rank.
        success_row: (bs,) float 0/1 label.
        n_global: total number of rows across all ranks.
        n_pos_global: total number of success rows across all ranks.

    Returns:
        g_row: (bs,) dL/dq_row.
        loss_sum: float sum of this rank's weighted BCE terms (the caller reduces across ranks).
        num_tp: float number of success rows with q_row > 0.
        num_tn: float number of failure rows with q_row <= 0.
    """
    n = max(n_global, 1)
    w_pos = n / (2 * max(n_pos_global, 1))
    w_neg = n / (2 * max(n_global - n_pos_global, 1))
    w_row = success_row * w_pos + (1 - success_row) * w_neg
    g_row = w_row * (torch.sigmoid(q_row) - success_row) / n
    loss_sum = (w_row * F.binary_cross_entropy_with_logits(q_row, success_row, reduction="none")).sum()
    pred = (q_row > 0).float()
    num_tp = (pred * success_row).sum()
    num_tn = ((1 - pred) * (1 - success_row)).sum()
    return g_row, float(loss_sum.item()), float(num_tp.item()), float(num_tn.item())


def _group_norm_reward(row_scores: torch.Tensor, response_mask: torch.Tensor,
                       index: np.ndarray, epsilon: float = 1e-6,
                       norm_adv_by_std_in_grpo: bool = True):
    """Group-relative normalization of a per-row scalar, broadcast over the response.

    Mean/std are computed across ALL rows (steps) sharing a group id `index` (uid) — the
    cross-step statistic gigpo/core_algos use for stability. Returns (bs, T).
    """
    device = row_scores.device
    scores = row_scores.clone()
    with torch.no_grad():
        for uid in np.unique(index):
            idx = np.where(index == uid)[0]
            idx_t = torch.as_tensor(idx, device=device, dtype=torch.long)
            vals = scores[idx_t]
            mu = vals.mean()
            if norm_adv_by_std_in_grpo:
                sigma = vals.std() if vals.numel() > 1 else torch.tensor(1.0, device=device)
                scores[idx_t] = (vals - mu) / (sigma + epsilon)
            else:
                scores[idx_t] = vals - mu
    return scores.unsqueeze(-1) * response_mask


def compute_istar_grpo_advantage(
    token_level_rewards: torch.Tensor,
    step_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    traj_index: np.ndarray,
    step_advantage_w: float = 1.0,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
):
    """iStar advantage: GRPO episode advantage + group-normalized step term.

    Args:
        token_level_rewards: (bs, T) sparse outcome reward; row sum == R(tau).
        step_rewards: (bs, T) implicit step reward r_t on each row (already scaled by beta,
            placed per step_granularity, and istar-normalized by the worker).
        response_mask: (bs, T).
        index: (bs,) GRPO group id (uid).
        traj_index: (bs,) trajectory id (traj_uid).
        step_advantage_w: alpha, weight on the step advantage (paper Eq.5).

    Returns:
        advantages: (bs, T)
        returns: (bs, T)   (== advantages, matching the other estimators)
    """
    # Step advantage: sum the per-row step reward to a scalar, group-normalize, broadcast.
    step_scalar = (step_rewards * response_mask).sum(dim=-1)
    step_adv = _group_norm_reward(
        step_scalar, response_mask, index, epsilon=epsilon,
        norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
    )

    episode_adv, _ = compute_grpo_outcome_advantage(
        token_level_rewards=token_level_rewards,
        response_mask=response_mask,
        index=index,
        traj_index=traj_index,
        epsilon=epsilon,
        norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
    )

    scores = episode_adv + step_advantage_w * step_adv
    return scores, scores


def compute_prime_grpo_advantage(
    token_level_rewards: torch.Tensor,
    step_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    traj_index: np.ndarray,
    step_advantage_w: float = 1.0,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
):
    """PRIME advantage (turn level): GRPO over the merged per-row reward R(tau) + w * r_t.

    Each row's outcome reward (row sum == R(tau)) and its implicit step reward are added
    before the group normalization, so the step reward shifts the row's score inside its
    uid group rather than forming a separate advantage term.

    Args:
        token_level_rewards: (bs, T) sparse outcome reward; row sum == R(tau).
        step_rewards: (bs, T) implicit step reward r_t (scaled by beta, placed per
            step_granularity, and istar-normalized by the worker).
        response_mask: (bs, T).
        index: (bs,) GRPO group id (uid).
        traj_index: (bs,) trajectory id (traj_uid).
        step_advantage_w: weight on the step reward inside the merged reward.

    Returns:
        advantages: (bs, T)
        returns: (bs, T)   (== advantages)
    """
    return compute_grpo_outcome_advantage(
        token_level_rewards=token_level_rewards + step_advantage_w * step_rewards,
        response_mask=response_mask,
        index=index,
        traj_index=traj_index,
        epsilon=epsilon,
        norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
    )
