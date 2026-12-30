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
HCAPO hindsight scoring pass (arXiv 2603.08754 §4.2): build a hindsight batch on
the driver and score it with the actor's `compute_log_prob` worker method.

For each step row we build the sequence  [ prompt_t + s_final(injected) | response_t ]
and read the policy's per-token log-probs of the SAME action tokens response_t,
now conditioned on the realized successful outcome s_final. We then reduce to

    pi_hind(a_t) = exp( (1 / T_temp) * mean_j log pi(y_j | y_<j, s_t, s_final) )    (Eq. 6)

The self-normalization (Eq. 7) and Q^H / advantage (Eq. 5/8) live in
`verl/trainer/ppo/core_hcapo.py`.

Details:
  * s_final for a trajectory = the `anchor_obs` of its last step (the terminal
    observation), carried per-row in non_tensor_batch.
  * only SUCCESSFUL trajectories (episode reward > 0) are scored; failed rows keep
    pi_hind=0 (sentinel) -> Q^H=0 since Q^H is proportional to R(tau). This also
    avoids injecting a "success" hindsight into a trajectory that failed.
  * the hindsight text is appended to the end of the decoded prompt (right before
    the action), conditioning the action on s_final.
"""

import numpy as np
import torch

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.utils.model import compute_position_id_with_mask

DEFAULT_HINDSIGHT_TEMPLATE = (
    "\n\n[Hindsight] It is now known that the task was ultimately completed "
    "successfully. The final state reached was:\n{s_final}\n"
    "Given this successful outcome, the action taken at this step was:"
)

# full_traj variant: condition on the ENTIRE realized future (every step's observation
# from the current step onward), not just the terminal state. {s_final} is filled with the
# ordered concatenation of future anchor_obs.
FULLTRAJ_HINDSIGHT_TEMPLATE = (
    "\n\n[Hindsight] It is now known that the task was ultimately completed "
    "successfully. The full sequence of states that followed was:\n{s_final}\n"
    "Given this successful outcome, the action taken at this step was:"
)

# return_r variant: condition on a compact scalar OUTCOME summary (success + reward + #turns)
# instead of an observation. Mirrors the offline `build_return_r_text`. Used when anchor_obs is a
# poor s_final (e.g. BabyAI, whose terminal observation is often an "action not recognized" string
# or a mid-episode scene rather than a goal-completion state). {s_final} is filled with that summary.
RETURNR_HINDSIGHT_TEMPLATE = (
    "\n\n[Hindsight] It is now known that the task was ultimately completed "
    "successfully. The final outcome was:\n{s_final}\n"
    "Given this successful outcome, the action taken at this step was:"
)


def _return_r_text(episode_reward: float, episode_length: int) -> str:
    """Compact scalar outcome summary (success + reward + #turns), mirroring the offline
    warmup.inputs.build_return_r_text. Success is implied True here (only successful trajectories
    are scored), so it is stated explicitly for parity with the offline format."""
    return (f"Success = True | Reward = {float(episode_reward):.4f} | "
            f"Total Turns = {int(episode_length)}")


def _strip_pad(text: str) -> str:
    # tokenizer.batch_decode(skip_special_tokens=False) leaves pad/im tokens; drop pads.
    return text.replace("<|endoftext|>", "").strip()


def build_hindsight_batch(
    batch: DataProto,
    tokenizer,
    max_prompt_length: int,
    max_response_length: int,
    truncation: str = "left",
    template: str = None,
    usefulltraj: bool = False,
    usereturnr: bool = False,
):
    """Construct the hindsight DataProto and the scored-row mask.

    Returns:
        hindsight_batch: DataProto with input_ids / attention_mask / position_ids /
            responses, same batch size and column widths as `batch`.
        scored: (bs,) bool np.array — True for rows that got s_final injected
            (successful trajectories). Unscored rows carry their original prompt.
    """
    traj_uids = batch.non_tensor_batch["traj_uid"]
    anchor_obs = batch.non_tensor_batch["anchor_obs"]
    traj_step_idx = np.asarray(batch.non_tensor_batch["traj_step_idx"], dtype=np.int64)

    prompts_tensor = batch.batch["prompts"]           # (bs, max_prompt_length), left-padded
    responses_tensor = batch.batch["responses"]       # (bs, max_response_length)
    attn_full = batch.batch["attention_mask"]         # (bs, P+R)
    resp_len = responses_tensor.size(1)
    response_attn = attn_full[:, -resp_len:]          # (bs, R) real-response mask

    # per-row episode return R(tau) -> trajectory success
    if "token_level_scores" in batch.batch:
        R = batch.batch["token_level_scores"].sum(dim=-1).cpu().numpy()
    else:
        R = batch.batch["token_level_rewards"].sum(dim=-1).cpu().numpy()

    if usefulltraj and usereturnr:
        raise ValueError("hcapo_usefulltraj and hcapo_usereturnr are mutually exclusive.")
    if template is None:
        if usereturnr:
            template = RETURNR_HINDSIGHT_TEMPLATE
        elif usefulltraj:
            template = FULLTRAJ_HINDSIGHT_TEMPLATE
        else:
            template = DEFAULT_HINDSIGHT_TEMPLATE

    bs = len(traj_uids)
    prompts_text = tokenizer.batch_decode(prompts_tensor, skip_special_tokens=False)

    # Per trajectory: success = any row's R > 0 (episode reward on every step's row).
    # s_final (default) = anchor_obs at the max step index. For usefulltraj we instead need
    # the ORDERED list of (step_idx, anchor_obs) so each row can be conditioned on the
    # states from ITS step onward -> precompute the sorted trajectory here, resolve per-row below.
    final_state = {}
    success = {}
    traj_states = {}  # uid -> list of (step_idx, obs_str) sorted by step
    for uid in np.unique(traj_uids):
        idx = np.where(traj_uids == uid)[0]
        last = idx[np.argmax(traj_step_idx[idx])]
        success[uid] = bool((R[idx] > 0).any())
        if usereturnr:
            # return_r: scalar outcome summary instead of an observation. episode_reward =
            # the per-episode return (same value on every row of the trajectory, so take the
            # last row's); #turns = number of step rows for this trajectory.
            final_state[uid] = _return_r_text(float(R[last]), len(idx))
        else:
            final_state[uid] = str(anchor_obs[last])
        if usefulltraj:
            order = idx[np.argsort(traj_step_idx[idx])]
            traj_states[uid] = [(int(traj_step_idx[j]), str(anchor_obs[j])) for j in order]

    def _future_text(uid, cur_step):
        # ordered concatenation of anchor_obs for steps >= cur_step (the realized future)
        parts = [f"State after step {s}:\n{o}" for s, o in traj_states[uid] if s >= cur_step]
        return "\n".join(parts) if parts else final_state[uid]

    device = prompts_tensor.device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    new_input_ids = []
    new_attn = []
    scored = np.zeros(bs, dtype=bool)
    for i in range(bs):
        uid = traj_uids[i]
        if success[uid]:
            scored[i] = True
            inject = _future_text(uid, int(traj_step_idx[i])) if usefulltraj else final_state[uid]
            # Overflow is spent on the INJECTED text, right-trimmed, not on the original
            # prompt. Previously the whole concatenation went to tokenize_and_postprocess_data
            # with truncation="left", which keeps the TAIL -- so an over-long row lost the head
            # of its own prompt (task instruction + current observation) while the injected
            # block survived intact. Measured on the val parquet: at a 4096 cap that hit 24.9%
            # of usefulltraj rows and destroyed the prompt entirely in 91/831; at the 8192 cap
            # those runs used it is 1.3% with none destroyed. Right-trimming the inject instead
            # keeps the prompt whole, and the template's trailing cue (~14 tok) is preserved
            # because only the {s_final} substitution shrinks.
            pre, _, suf = template.partition("{s_final}")
            base_txt = _strip_pad(prompts_text[i])
            fixed_len = len(tokenizer.encode(base_txt + pre, add_special_tokens=False)) \
                + len(tokenizer.encode(suf, add_special_tokens=False))
            inject_ids = tokenizer.encode(inject, add_special_tokens=False)
            room = max_prompt_length - fixed_len
            if len(inject_ids) > room:
                inject = tokenizer.decode(inject_ids[:max(0, room)])
            prompt_txt = base_txt + template.format(s_final=inject)
            ids, mask = verl_F.tokenize_and_postprocess_data(
                prompt=prompt_txt,
                tokenizer=tokenizer,
                max_length=max_prompt_length,
                pad_token_id=pad_id,
                left_pad=True,
                truncation=truncation,
            )
            new_input_ids.append(ids[0])
            new_attn.append(mask[0])
        else:
            # unscored: keep original prompt (its pi_hind is discarded downstream). The
            # original prompt is width P0 = prompts_tensor.size(1) (training max_prompt_length),
            # but scored rows are tokenized to max_prompt_length, which may be LARGER (the
            # hindsight pass uses its own, bigger cap). Left-pad/left-trim the original to
            # max_prompt_length so every row is the same width for torch.stack below.
            orig_ids = prompts_tensor[i].cpu()
            orig_attn = attn_full[i, :prompts_tensor.size(1)].cpu()
            P0 = orig_ids.size(0)
            if P0 < max_prompt_length:                      # left-pad
                padn = max_prompt_length - P0
                orig_ids = torch.cat([torch.full((padn,), pad_id, dtype=orig_ids.dtype), orig_ids])
                orig_attn = torch.cat([torch.zeros(padn, dtype=orig_attn.dtype), orig_attn])
            elif P0 > max_prompt_length:                    # left-trim
                orig_ids = orig_ids[-max_prompt_length:]
                orig_attn = orig_attn[-max_prompt_length:]
            new_input_ids.append(orig_ids)
            new_attn.append(orig_attn)

    prompt_ids = torch.stack(new_input_ids, dim=0).to(device)          # (bs, P)
    prompt_attn = torch.stack(new_attn, dim=0).to(device)              # (bs, P)

    input_ids = torch.cat([prompt_ids, responses_tensor], dim=1)       # (bs, P+R)
    attention_mask = torch.cat([prompt_attn, response_attn], dim=1)    # (bs, P+R)
    position_ids = compute_position_id_with_mask(attention_mask)

    hindsight_batch = DataProto.from_dict(
        tensors={
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "responses": responses_tensor,
        }
    )
    return hindsight_batch, scored


def reduce_pi_hind(hindsight_log_probs: torch.Tensor, response_mask: torch.Tensor,
                   scored: np.ndarray, temp: float = 5.0,
                   rho_source: str = "logh", old_log_probs: torch.Tensor = None):
    """Eq. 6: pi_hind = exp( mean_j log h(y_j | ..., s_final) / T_temp ).

    Args:
        hindsight_log_probs: (bs, R) per-token log-probs from the hindsight forward.
        response_mask: (bs, R) valid-response-token mask.
        scored: (bs,) which rows were actually injected/scored.
        temp: sharpening temperature T_temp.
        rho_source: what the hindsight score measures:
            "logh"   - log h as-is.
            "loghpi" - subtract the actor's old_log_probs first, so the score is the
                       hindsight RATIO log(h/pi) (the policy's own competence removed).
        old_log_probs: (bs, R) actor per-token log-probs; required for rho_source="loghpi".

    Returns:
        pi_hind: (bs,) hindsight score; 0.0 for unscored rows (sentinel for core_hcapo).
    """
    m = response_mask.to(hindsight_log_probs.dtype)
    tok = m.sum(dim=-1).clamp(min=1.0)
    hind_lp = hindsight_log_probs
    if rho_source == "loghpi":
        assert old_log_probs is not None, "rho_source='loghpi' requires old_log_probs"
        hind_lp = hindsight_log_probs - old_log_probs.to(hindsight_log_probs.dtype)
    mean_logp = (hind_lp * m).sum(dim=-1) / tok                       # mean over |a_t|
    if rho_source == "loghpi":
        mean_logp = mean_logp.clamp(-30.0, 30.0)
    pi_hind = torch.exp(mean_logp / float(temp))
    scored_t = torch.as_tensor(scored, device=pi_hind.device)
    pi_hind = torch.where(scored_t, pi_hind, torch.zeros_like(pi_hind))
    return pi_hind
