"""
Shared LHCA input-build code — the SINGLE source of truth for both the online rollout
worker and the offline adapter warmup (`warmup/adapter/`).

--------------------------------------------------------------------------------
THE SEQUENCE  (causal, no custom mask)

Every sample is one (trajectory, step) pair laid out as a single CAUSAL token stream:

    [ future_prompt | future | prompt_t | response_t ]
      <------------ context ------------> <- loss ->

The future is placed BEFORE the current step, so plain left-to-right causal attention
already lets response_t condition on the whole outcome — no bidirectional / block mask is
needed. Attention is ordinary causal (flash_attention_2).
Loss / scoring is on `response_t` tokens ONLY (the final block).

`future_prompt` is a fixed per-input-type header (see FUTURE_PROMPT) that tells the model
the future is hindsight context. A compact return summary `return_r` (success + reward +
#turns) is ALWAYS appended to the `future` and NEVER truncated. `lhca_input_type` selects
what precedes return_r inside the future segment:

  return_r    future = return_r only
  o_final     future = final-state observation + return_r
  full_traj   future = the ACTUAL subsequent turns + return_r
"""

import re
from collections import defaultdict

import numpy as np
import torch

ENDOFTEXT = "<|endoftext|>"

INPUT_TYPES = ("return_r", "o_final", "full_traj")

# Fixed header prepended before the `future` segment, per input type. Tells the model the
# following text is the hindsight outcome it should condition the current action on.
FUTURE_PROMPT = {
    "return_r":  "Given the eventual outcome below, produce the action for the current step.\n",
    "o_final":   "Given the final state and outcome below, produce the action for the current step.\n",
    "full_traj": "Given how the episode continues below, produce the action for the current step.\n",
}


# =============================================================================
# Text helpers
# =============================================================================

def strip_pad(text: str) -> str:
    return text.replace(ENDOFTEXT, "")


def extract_number(prompt):
    m = re.search(r'Prior to this step, you have already taken (\d+) steps?', prompt)
    num = int(m.group(1)) if m else 0
    return num


def sort_trajectories(traj_dict):
    return {k: sorted(v, key=lambda x: extract_number(x['prompt'])) for k, v in traj_dict.items()}


def extract_extension_user_turn(prompt: str) -> str:
    """Minimal user turn for a `full_traj` future extension.

    Keeps step number / observation / admissible actions / instruction, dropping the
    task description and history (which the base prompt already carries). Falls back
    progressively if the expected markers are absent.
    """
    cleaned = strip_pad(prompt)
    marker = "You are now at step"
    idx = cleaned.find(marker)
    if idx == -1:
        marker = "Your current observation is:"
        idx = cleaned.find(marker)
    if idx == -1:
        start = cleaned.rfind("<|im_start|>user\n")
        end = cleaned.find("<|im_end|>", start) + len("<|im_end|>\n")
        return cleaned[start:end]

    end_idx = cleaned.find("<|im_end|>", idx) + len("<|im_end|>\n")
    content = cleaned[idx:end_idx - len("<|im_end|>\n")]
    return f"<|im_start|>user\n{content}<|im_end|>\n"


def build_return_r_text(success: bool, episode_reward: float, episode_length: int) -> str:
    """The `return_r` future tail: a compact scalar outcome summary.

    Success + reward + #turns. ALWAYS appended (for EVERY input type) and NEVER
    truncated — it is the protected tail of the future segment.
    """
    parts = [
        f"Success = {bool(success)}",
        f"Reward = {float(episode_reward):.4f}",
        f"Total Turns = {int(episode_length)}",
    ]
    return "\nOutcome: " + " | ".join(parts)


def build_o_final_text(anchor_obs_final, max_anchor_chars: int = 2000) -> str:
    """The `o_final` observation: the final-state page (anchor_obs of the last step).

    Capped at `max_anchor_chars` — the same per-observation cap `full_traj` applies to
    each of its turns, so any future segment obeys one rule. Truncatable: on overflow this
    is spent before the prompt and before `return_r`. Returns "" when no final anchor is
    available (o_final then degenerates to return_r).
    """
    if anchor_obs_final is None:
        return ""
    obs = strip_pad(str(anchor_obs_final))
    if len(obs) > max_anchor_chars:
        obs = obs[:max_anchor_chars]
    return f"\nFinal state: {obs}"


# =============================================================================
# Per-step sequence builders
#
# All return the SAME tuple -> one collator downstream:
#     (input_ids: list[int], loss_mask: np.ndarray[bool])
#
# Each encodes header / future / prompt / response / return_r SEPARATELY and concatenates
# token ids, rather than encoding the joined text. This keeps segment boundaries exactly on
# token boundaries (no BPE merge across a seam), so the loss mask cannot drift by a token,
# and makes block lengths ADDITIVE, which lets `_assemble` fix an overflow in a single pass.
# =============================================================================

def _assemble(header_ids, mid_ids, return_r_ids, prompt_ids, response_ids, max_length):
    """Order the causal blocks, enforce `max_length`, and return (input_ids, loss_mask).

    LAYOUT.
      [ header | mid | return_r | prompt | response ]
      = [ future_prompt | (o_final obs / full_traj turns) | return_r | prompt_t | response_t ]

    The `future` segment is (header + mid + return_r); `mid` is its truncatable part
    (o_final obs / full_traj turns — empty for return_r), `return_r` is protected, `header`
    is the fixed input-type prompt. response_t is the final block and carries the loss.

    TRUNCATION. Overflow is spent on `mid` first (right-trimmed, keeping its head), then on
    `prompt` (left-trimmed). `header`, `return_r`, and the response span are NEVER
    truncated. A single measure-and-reslice pass is exact because these are token lists, so
    lengths are additive.

    This is the second of two layers. `build_full_traj_sequence` sizes `mid` up front so it
    ends on a whole-turn boundary (layer 1, the primary mechanism); this function is the net
    that catches whatever that budget did not account for. On the common path it is a no-op.

    TLDR; truncation occurs only for mid_ids and prompt_ids.
    """
    def lay(m_ids, p_ids):
        ids = (list(header_ids) + list(m_ids) + list(return_r_ids)
               + list(p_ids) + list(response_ids))
        rs = len(header_ids) + len(m_ids) + len(return_r_ids) + len(p_ids)
        return ids, rs

    mid_ids = list(mid_ids)
    input_ids, resp_start = lay(mid_ids, prompt_ids)

    over = len(input_ids) - max_length
    if over > 0:
        # right-trim `mid`: keep its head, drop `over` tokens off its tail. header/return_r
        # /prompt/response untouched.
        mid_ids = mid_ids[: max(0, len(mid_ids) - over)]
        input_ids, resp_start = lay(mid_ids, prompt_ids)

    if len(input_ids) > max_length:
        # `mid` trimmed fully and still over -> left-trim the prompt. return_r/response intact.
        cut = len(input_ids) - max_length
        prompt_ids = list(prompt_ids)[cut:]
        input_ids, resp_start = lay(mid_ids, prompt_ids)

    resp_end = resp_start + len(response_ids)
    if len(input_ids) > max_length:
        # Only reachable if header + return_r + response alone exceed max_length (online
        # caps the response at ~512 against a 4096+ window, so this does not occur in
        # practice).
        input_ids = input_ids[:max_length]
    seq_len = len(input_ids)
    loss_mask = np.zeros(seq_len, dtype=bool)
    loss_mask[min(resp_start, seq_len):min(resp_end, seq_len)] = True

    return input_ids, loss_mask


def build_return_r_sequence(steps, step_idx, tokenizer, header_ids, return_r_ids,
                            max_length=4096):
    """`return_r`: future = return summary only.

        [ future_prompt | return_r | prompt_t | response_t ]

    Truncation (see `_assemble`): return_r/header never cut; overflow left-trims the
    prompt; response_t is never cut.
    """
    prompt = strip_pad(steps[step_idx]["prompt"])
    response = strip_pad(steps[step_idx]["response"])

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    response_ids = tokenizer.encode(response, add_special_tokens=False)

    return _assemble(header_ids, [], return_r_ids, prompt_ids, response_ids, max_length)


def build_o_final_sequence(steps, step_idx, tokenizer, header_ids, o_final_ids,
                           return_r_ids, max_length=4096):
    """`o_final`: future = final-state observation + return summary.

        [ future_prompt | o_final obs | return_r | prompt_t | response_t ]

    Truncation (see `_assemble`): drop the o_final obs from the RIGHT first, then left-trim
    the prompt; header/return_r/response_t are never cut.
    """
    prompt = strip_pad(steps[step_idx]["prompt"])
    response = strip_pad(steps[step_idx]["response"])

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    response_ids = tokenizer.encode(response, add_special_tokens=False)

    return _assemble(header_ids, o_final_ids, return_r_ids, prompt_ids, response_ids, max_length)


def build_full_traj_sequence(steps, step_idx, tokenizer, header_ids, return_r_ids,
                             max_length=4096, future_start=0, max_anchor_chars=2000):
    """`full_traj`: future = the ACTUAL subsequent turns + return summary.

        [ future_prompt | future turns | return_r | prompt_t | response_t ]

    Each future turn is rendered as
    `extract_extension_user_turn(prompt_k) + "<|im_start|>assistant\\n" + response_k`.

    TRUNCATION. Three bounds, applied in this order, so response_t / return_r / header are
    NEVER cut:
      1. `max_anchor_chars` caps each future TURN's text — the same per-observation cap
         `o_final` applies to its obs, so any future segment obeys one rule.
      2. the token budget `max_length - len(header) - len(return_r) - prompt - response`
         bounds how many turns are added; turns are appended whole and we stop before one
         would overflow. Because the budget is computed UP FRONT, the future ends on a
         whole-turn boundary and header/return_r/prompt/response always fit.
      3. `_assemble`'s generic overflow net, which right-trims the turns by whatever (2)
         did not account for. Normally a no-op.

    Returns (input_ids, loss_mask, future_ratio) — `future_ratio` is the fraction of
    available later steps that fit, for the diagnostic log.
    """
    prompt = strip_pad(steps[step_idx]["prompt"])
    response = strip_pad(steps[step_idx]["response"])

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    response_ids = tokenizer.encode(response, add_special_tokens=False)

    # Reserve everything that is NOT the truncatable turns, so all of it always survives.
    budget = (max_length - len(header_ids) - len(return_r_ids)
              - len(prompt_ids) - len(response_ids))

    mid_ids = []
    first_k = step_idx + 1 + future_start
    n_available = max(0, len(steps) - first_k)
    n_added = 0
    for k in range(first_k, len(steps)):
        user_turn = extract_extension_user_turn(steps[k]["prompt"])
        response_k = strip_pad(steps[k]["response"])
        turn_text = user_turn + "<|im_start|>assistant\n" + response_k
        if len(turn_text) > max_anchor_chars:
            turn_text = turn_text[:max_anchor_chars]

        turn_ids = tokenizer.encode(turn_text, add_special_tokens=False)
        if len(mid_ids) + len(turn_ids) > budget:
            break
        mid_ids.extend(turn_ids)
        n_added += 1

    input_ids, loss_mask = _assemble(
        header_ids, mid_ids, return_r_ids, prompt_ids, response_ids, max_length)

    future_ratio = (n_added / n_available) if n_available else 1.0
    return input_ids, loss_mask, future_ratio


# =============================================================================
# Trajectory reconstruction (online)
# =============================================================================

def pack_trajectories_for_dp(traj_uids, num_ranks):
    """Reorder row indices so DP positional chunking keeps a trajectory on one rank.

    Best-fit decreasing bin packing. Returns (sort_idx, num_complete).
    """
    from collections import Counter

    traj_counts = Counter(traj_uids)
    capacity = len(traj_uids) // num_ranks

    trajs_sorted = sorted(traj_counts.items(), key=lambda x: x[1], reverse=True)
    rank_loads = [0] * num_ranks
    traj_to_rank = {}

    for uid, count in trajs_sorted:
        best_rank, best_remaining = None, float('inf')
        for r in range(num_ranks):
            remaining = capacity - rank_loads[r] - count
            if 0 <= remaining < best_remaining:
                best_remaining = remaining
                best_rank = r
        if best_rank is not None:
            traj_to_rank[uid] = best_rank
            rank_loads[best_rank] += count

    assigned_indices = [[] for _ in range(num_ranks)]
    unassigned_indices = []
    for i, uid in enumerate(traj_uids):
        if uid in traj_to_rank:
            assigned_indices[traj_to_rank[uid]].append(i)
        else:
            unassigned_indices.append(i)

    sort_idx = np.array([i for rank_list in assigned_indices for i in rank_list] + unassigned_indices)
    return sort_idx, len(traj_to_rank)


def reconstruct_trajectories(batch, tokenizer):
    """Rebuild trajectory step-dicts from a DataProto batch, grouped by traj_uid.

    Carries everything any input type needs: decoded prompt/response, per-step
    reward/validity, and (for `o_final`) `anchor_obs` + trajectory-level
    `episode_reward`/`episode_length`. The o_final fields are optional so a rollout
    that does not stamp them still works for `return_r` / `full_traj`.
    """
    traj_uids = batch.non_tensor_batch['traj_uid']
    prompts_tensor = batch.batch['prompts']
    responses_tensor = batch.batch['responses']

    n = len(traj_uids)
    is_action_valid = batch.non_tensor_batch.get('is_action_valid', np.ones(n, dtype=bool))
    global_row_indices = batch.batch['_lhca_global_row_idx'].cpu().numpy()
    traj_step_idx = batch.non_tensor_batch['traj_step_idx']

    # o_final-only fields; absent for a return_r / full_traj-only rollout.
    anchor_obs = batch.non_tensor_batch.get('anchor_obs', None)
    episode_rewards = batch.non_tensor_batch.get('episode_rewards', None)
    episode_lengths = batch.non_tensor_batch.get('episode_lengths', None)

    prompts_text = tokenizer.batch_decode(prompts_tensor, skip_special_tokens=False)
    responses_text = tokenizer.batch_decode(responses_tensor, skip_special_tokens=False)

    if 'token_level_scores' in batch.batch:
        rewards = batch.batch['token_level_scores'].sum(dim=-1).cpu().numpy()
    elif 'rewards' in batch.non_tensor_batch:
        rewards = batch.non_tensor_batch['rewards'].astype(float)
    else:
        rewards = np.zeros(n)

    trajectories = {}
    for i, uid in enumerate(traj_uids):
        step = {
            "prompt": prompts_text[i],
            "response": responses_text[i],
            "is_action_valid": bool(is_action_valid[i]),
            "reward": float(rewards[i]),
            "global_row_idx": int(global_row_indices[i]),
            "traj_step_idx": int(traj_step_idx[i]),
        }
        if anchor_obs is not None:
            step["anchor_obs"] = anchor_obs[i]
        if episode_rewards is not None:
            step["episode_reward"] = float(episode_rewards[i])
        if episode_lengths is not None:
            step["episode_length"] = int(episode_lengths[i])
        trajectories.setdefault(uid, []).append(step)

    trajectories = sort_trajectories(trajectories)

    # Sanity: the prompt-text sort must agree with the step index stamped at rollout.
    for uid, steps in trajectories.items():
        stamped = [s["traj_step_idx"] for s in steps]
        if stamped != sorted(stamped):
            print(f"[LHCA][step_idx-check] MISMATCH uid={uid}: extract_number order "
                  f"gives traj_step_idx sequence {stamped} (not monotonic)", flush=True)

    return trajectories


# =============================================================================
# Sample building (dispatch on input_type)
# =============================================================================

def tokenize_samples(trajectories, tokenizer, lhca_input_type, max_length=4096,
                     max_anchor_chars=2000, future_start=0, traj_loss_reweight=0.0):
    """Build one sample per valid (trajectory, step) for the requested input type.

    `return_r` is built once per trajectory and appended for EVERY input type; the
    per-type `future_prompt` header is prepended. `o_final` adds the final-state obs in
    front of return_r; `full_traj` adds the subsequent turns.

    Returns (samples, sample_keys) where each sample has input_ids (LongTensor),
    loss_mask (BoolTensor), weight (float) — the same shape for all input types, so the
    collator is shared.
    """
    assert lhca_input_type in INPUT_TYPES, \
        f"lhca_input_type must be one of {INPUT_TYPES}, got {lhca_input_type!r}"

    header_ids = tokenizer.encode(FUTURE_PROMPT[lhca_input_type], add_special_tokens=False)

    samples, sample_keys = [], []
    trunc = []
    future_stats = defaultdict(list)

    for traj_uid, steps in trajectories.items():
        episode_length = len(steps)
        weight = 1.0 / (episode_length ** traj_loss_reweight) if traj_loss_reweight else 1.0

        # Trajectory-level future pieces, built ONCE and shared across the traj's steps.
        last = steps[-1]
        er = last.get("episode_reward", last.get("reward", 0.0))
        el = last.get("episode_length", episode_length)
        return_r_ids = tokenizer.encode(
            build_return_r_text(er > 0, er, el), add_special_tokens=False)

        o_final_ids = None
        if lhca_input_type == "o_final":
            anchor_final = last.get("anchor_obs", None)
            o_final_ids = tokenizer.encode(
                build_o_final_text(anchor_final, max_anchor_chars=max_anchor_chars),
                add_special_tokens=False)

        for step_idx in range(len(steps)):
            if not steps[step_idx]["is_action_valid"]:
                continue

            if lhca_input_type == "return_r":
                input_ids, loss_mask = build_return_r_sequence(
                    steps, step_idx, tokenizer=tokenizer,
                    header_ids=header_ids, return_r_ids=return_r_ids, max_length=max_length,
                )
                trunc.append(len(input_ids) >= max_length)
            elif lhca_input_type == "o_final":
                input_ids, loss_mask = build_o_final_sequence(
                    steps, step_idx, tokenizer=tokenizer,
                    header_ids=header_ids, o_final_ids=o_final_ids,
                    return_r_ids=return_r_ids, max_length=max_length,
                )
                trunc.append(len(input_ids) >= max_length)
            else:  # full_traj
                input_ids, loss_mask, future_ratio = build_full_traj_sequence(
                    steps, step_idx, tokenizer=tokenizer, header_ids=header_ids,
                    return_r_ids=return_r_ids, max_length=max_length,
                    future_start=future_start, max_anchor_chars=max_anchor_chars,
                )
                future_stats[step_idx].append(future_ratio)
                trunc.append(future_ratio < 1.0)

            if loss_mask.sum() == 0:
                # response span was cut entirely (context alone >= max_length) -> unusable.
                continue

            samples.append({
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "loss_mask": torch.from_numpy(loss_mask),
                "weight": weight,
            })
            sample_keys.append({
                "traj_uid": traj_uid,
                "step_idx": step_idx,
                "global_row_idx": steps[step_idx]["global_row_idx"],
            })

    trunc_ratio = (sum(trunc) / len(trunc)) if trunc else 0.0
    print(f"[LHCA] input_type={lhca_input_type} truncation-affected samples: {trunc_ratio}", flush=True)
    if future_stats:
        avg = {k: (sum(v) / len(v) if v else 0.0) for k, v in future_stats.items()}
        print(f"[LHCA] future addition ratio per step: {avg}", flush=True)

    return samples, sample_keys


# =============================================================================
# Collate (causal, right-padded; no custom mask)
# =============================================================================

def pad_to_power2(max_len: int, cap: int = 8192) -> int:
    """Round up to the nearest power of 2, capped at `cap`.

    Padding to a fixed set of shapes keeps the compiled causal trunk from re-specializing
    on every new sequence length.
    """
    n = 1
    while n < max_len:
        n <<= 1
    return min(n, cap)


class LhcaCollator:
    """Right-pad a batch to a power-of-2 length; emit input_ids + labels + loss_mask + weights.

    Causal layout -> ordinary attention_mask (1 for real tokens, 0 for padding); the model
    uses standard flash-attention causal masking. No block mask, no seq/traj lens.
    """

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, samples: list) -> dict:
        batch_size = len(samples)
        max_len = pad_to_power2(max(s["input_ids"].size(0) for s in samples))

        input_ids = torch.full((batch_size, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros(batch_size, max_len, dtype=torch.long)
        labels = torch.full((batch_size, max_len), -100, dtype=torch.long)
        loss_mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
        weights = torch.ones(batch_size, dtype=torch.float32)

        for i, sample in enumerate(samples):
            seq_len = sample["input_ids"].size(0)
            input_ids[i, :seq_len] = sample["input_ids"]
            attention_mask[i, :seq_len] = 1
            loss_mask[i, :seq_len] = sample["loss_mask"]
            weights[i] = sample.get("weight", 1.0)

            labels[i, :seq_len] = sample["input_ids"]
            labels[i, ~loss_mask[i]] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "loss_mask": loss_mask,
            "weights": weights,
        }
