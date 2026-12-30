"""
Shared LHCA-BIDI input-build code — the SINGLE source of truth for both the online
rollout worker (`verl/workers/fsdp_workers.py`) and the offline adapter warmup
(`warmup/adapter_bidi/`).

WHY ONE FILE: the online token stream must byte-match what the offline adapter was
trained on, or the adapter is being queried on a distribution it never saw. Here that
invariant holds *by construction* — both sides import these functions.

--------------------------------------------------------------------------------
THE SEQUENCE

Every sample is one (trajectory, step) pair laid out as a single token stream split
into two segments at `traj_len` (= len(prompt_t) + len(response_t)):

    [ prompt_t | response_t ]  [ future ]
    <------- traj -------->    <- future ->
                traj_len ------^

`lhca_input_type` selects what fills the `future` segment. A compact return summary
`return_r` (success + reward + #turns) is ALWAYS appended LAST and is NEVER truncated:

  return_r    future = return_r only.
  o_final     future = final-state observation + return_r.
  full_traj   future = the ACTUAL subsequent turns + return_r.

So `o_final` = `return_r` with the final page in front of it, and `full_traj` =
`return_r` with the real later turns in front of it. Loss / scoring is on `response_t`
tokens ONLY, in every case.

--------------------------------------------------------------------------------
THE MASK (one function, `build_block_mask`)

  traj query (q < traj_len):  causal within traj  OR  ANY future token
  future query:               future-only, causal

So response_t sees its causal prefix plus the whole future -> h(a_t | s_t, future),
the hindsight probability. The future segment attends only within itself.

The `& kv_is_future` term on the future-query rule is LOAD-BEARING: without it the
future attends back into prompt/response, which across layers relays response info
into the future and then back, letting a response token reach its own next-token
label. That bug collapsed offline val loss 0.34 -> 0.007 in testing.
Never widen the future-query rule.
"""

import re
from collections import defaultdict

import numpy as np
import torch

ENDOFTEXT = "<|endoftext|>"

INPUT_TYPES = ("return_r", "o_final", "full_traj")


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
    truncated — it occupies the protected `tail` slot in `_assemble`.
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
    each of its turns, so any future segment obeys one rule. Truncatable: on overflow
    this is spent before the prompt and before `return_r`. Returns "" when no final
    anchor is available (o_final then degenerates to return_r).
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
# All return the SAME tuple -> one collator + one mask downstream:
#     (input_ids: list[int], loss_mask: np.ndarray[bool], traj_len: int)
#
# Each encodes prompt / response / future / return_r SEPARATELY and concatenates
# token ids, rather than encoding the joined text. This keeps the segment boundaries
# exactly on token boundaries (no BPE merge across a seam), so `traj_len` is exact and
# the loss mask cannot drift by a token. It also makes block lengths ADDITIVE, which is
# what lets `_assemble` fix an overflow in a single pass (see below).
# =============================================================================

def _assemble(prompt_ids, response_ids, future_ids, tail_ids, max_length):
    """Order the blocks, enforce `max_length`, and return (input_ids, loss_mask, traj_len).

    LAYOUT.
      [ prompt | response ][ future | tail ]   traj_len = prompt+response
      -> response_t attends its causal prefix AND the whole future segment
         (future + tail), i.e. the retrocausal / bidirectional-suffix layout.

    `tail` is the protected part of the future (the `return_r` summary); `future` is the
    truncatable part (the o_final observation, or the full_traj turns — empty for
    return_r).

    TRUNCATION. Overflow is spent on `future` first (right-trimmed, keeping its head),
    then on `prompt` (left-trimmed). `tail` (return_r) and the response span are NEVER
    truncated. A single measure-and-reslice pass is exact because these are token lists,
    so lengths are additive.

    This is the second of two layers. `build_full_traj_sequence` sizes the future up
    front so it ends on a whole-turn boundary (layer 1, the primary mechanism); this
    function is the net that catches whatever that budget did not account for — e.g. a
    prompt template's own wrapper tokens. On the common path it is a no-op.
    """
    def lay(p_ids, f_ids):
        ids = list(p_ids) + list(response_ids) + list(f_ids) + list(tail_ids)
        rs = len(p_ids)
        tl = len(p_ids) + len(response_ids)
        return ids, rs, tl

    future_ids = list(future_ids)
    input_ids, resp_start, traj_len = lay(prompt_ids, future_ids)

    over = len(input_ids) - max_length
    if over > 0:
        # right-trim the future: keep its head, drop `over` tokens off its tail.
        # return_r (tail_ids) is untouched.
        future_ids = future_ids[: max(0, len(future_ids) - over)]
        input_ids, resp_start, traj_len = lay(prompt_ids, future_ids)

    if len(input_ids) > max_length:
        # future exhausted and still over -> left-trim the prompt. return_r stays intact.
        cut = len(input_ids) - max_length
        prompt_ids = list(prompt_ids)[cut:]
        input_ids, resp_start, traj_len = lay(prompt_ids, future_ids)

    resp_end = resp_start + len(response_ids)
    if len(input_ids) > max_length:
        # Only reachable if response + return_r alone exceed max_length (online caps the
        # response at max_response_length, ~512, against a 4096+ window, so this does not
        # occur in practice).
        input_ids = input_ids[:max_length]
    seq_len = len(input_ids)
    loss_mask = np.zeros(seq_len, dtype=bool)
    loss_mask[min(resp_start, seq_len):min(resp_end, seq_len)] = True

    return input_ids, loss_mask, traj_len


def build_return_r_sequence(steps, step_idx, tokenizer, return_r_ids, max_length=4096):
    """`return_r`: the future is the return summary only.

        [ prompt_t | response_t | return_r ]

    Args:
        return_r_ids: pre-encoded return_r ids (trajectory-level, shared across steps).

    Truncation (see `_assemble`): return_r is never cut; overflow left-trims the prompt;
    response_t is never cut.
    """
    prompt = strip_pad(steps[step_idx]["prompt"])
    response = strip_pad(steps[step_idx]["response"])

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    response_ids = tokenizer.encode(response, add_special_tokens=False)

    return _assemble(prompt_ids, response_ids, [], return_r_ids, max_length)


def build_o_final_sequence(steps, step_idx, tokenizer, o_final_ids, return_r_ids,
                           max_length=4096):
    """`o_final`: the future is the final-state observation + the return summary.

        [ prompt_t | response_t | o_final obs | return_r ]

    Args:
        o_final_ids:  pre-encoded final-state obs ids (trajectory-level). Truncatable.
        return_r_ids: pre-encoded return summary ids (trajectory-level). Protected tail.

    Truncation (see `_assemble`): drop the o_final obs from the RIGHT first, then
    left-trim the prompt; return_r and response_t are never cut.
    """
    prompt = strip_pad(steps[step_idx]["prompt"])
    response = strip_pad(steps[step_idx]["response"])

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    response_ids = tokenizer.encode(response, add_special_tokens=False)

    return _assemble(prompt_ids, response_ids, o_final_ids, return_r_ids, max_length)


def build_full_traj_sequence(steps, step_idx, tokenizer, return_r_ids, max_length=4096,
                             future_start=0, max_anchor_chars=2000):
    """`full_traj`: the future is the ACTUAL subsequent turns + the return summary.

        [ prompt_t | response_t | future turns | return_r ]

    Each future turn is rendered as
    `extract_extension_user_turn(prompt_k) + "<|im_start|>assistant\\n" + response_k`.

    TRUNCATION. Three bounds, applied in this order, so response_t and return_r are NEVER
    cut:
      1. `max_anchor_chars` caps each future TURN's text — the same per-observation cap
         `o_final` applies to its obs, so any future segment obeys one rule. Typical
         turns are well under the cap, so this guards against pathological observations
         rather than cutting routinely.
      2. the token budget `max_length - traj_len - len(return_r)` bounds how many turns
         are added; turns are appended whole and we stop before one would overflow.
         Because the budget is computed UP FRONT (with return_r's budget reserved), the
         future ends on a whole-turn boundary and return_r always fits.
      3. `_assemble`'s generic overflow net, which right-trims the turns by whatever
         (2) did not account for. Normally a no-op; it exists so a caller that appends
         its own wrapper text around these blocks cannot push the sequence over.

    Returns (input_ids, loss_mask, traj_len, future_ratio) — `future_ratio` is the
    fraction of available later steps that fit, for the diagnostic log.
    """
    prompt = strip_pad(steps[step_idx]["prompt"])
    response = strip_pad(steps[step_idx]["response"])

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    response_ids = tokenizer.encode(response, add_special_tokens=False)

    traj_len = len(prompt_ids) + len(response_ids)

    # Reserve return_r's budget BEFORE adding turns, so it always survives (protected tail).
    budget = max_length - traj_len - len(return_r_ids)

    future_ids = []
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
        if len(future_ids) + len(turn_ids) > budget:
            break
        future_ids.extend(turn_ids)
        n_added += 1

    input_ids, loss_mask, traj_len = _assemble(
        prompt_ids, response_ids, future_ids, return_r_ids, max_length)

    future_ratio = (n_added / n_available) if n_available else 1.0
    return input_ids, loss_mask, traj_len, future_ratio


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
            print(f"[LHCA-BIDI][step_idx-check] MISMATCH uid={uid}: extract_number order "
                  f"gives traj_step_idx sequence {stamped} (not monotonic)", flush=True)

    return trajectories


# =============================================================================
# Sample building (dispatch on input_type)
# =============================================================================

def tokenize_samples(trajectories, tokenizer, lhca_input_type, max_length=4096,
                     max_anchor_chars=2000, future_start=0, traj_loss_reweight=0.0):
    """Build one sample per valid (trajectory, step) for the requested input type.

    `return_r` is built once per trajectory and appended for EVERY input type. `o_final`
    adds the final-state obs in front of it; `full_traj` adds the subsequent turns in
    front of it.

    Returns (samples, sample_keys) where each sample has input_ids (LongTensor),
    loss_mask (BoolTensor), traj_len (LongTensor), weight (float) — the same shape for
    all input types, so the collator and mask are shared.
    """
    assert lhca_input_type in INPUT_TYPES, \
        f"lhca_input_type must be one of {INPUT_TYPES}, got {lhca_input_type!r}"

    samples, sample_keys = [], []
    trunc = []
    future_stats = defaultdict(list)

    for traj_uid, steps in trajectories.items():
        episode_length = len(steps)
        weight = 1.0 / (episode_length ** traj_loss_reweight) if traj_loss_reweight else 1.0

        # Trajectory-level future pieces, built ONCE and shared across the traj's steps.
        # return_r is always needed; o_final obs only for the o_final input type.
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
                input_ids, loss_mask, traj_len = build_return_r_sequence(
                    steps, step_idx, tokenizer=tokenizer,
                    return_r_ids=return_r_ids, max_length=max_length,
                )
                # Anything dropped? `_assemble` fills max_length exactly when it had to
                # trim, and stays under it otherwise.
                trunc.append(len(input_ids) >= max_length)
            elif lhca_input_type == "o_final":
                input_ids, loss_mask, traj_len = build_o_final_sequence(
                    steps, step_idx, tokenizer=tokenizer,
                    o_final_ids=o_final_ids, return_r_ids=return_r_ids,
                    max_length=max_length,
                )
                trunc.append(len(input_ids) >= max_length)
            else:  # full_traj
                input_ids, loss_mask, traj_len, future_ratio = build_full_traj_sequence(
                    steps, step_idx, tokenizer=tokenizer, return_r_ids=return_r_ids,
                    max_length=max_length, future_start=future_start,
                    max_anchor_chars=max_anchor_chars,
                )
                future_stats[step_idx].append(future_ratio)
                trunc.append(future_ratio < 1.0)

            if loss_mask.sum() == 0:
                # response span was cut entirely (traj alone >= max_length) -> unusable.
                continue

            samples.append({
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "loss_mask": torch.from_numpy(loss_mask),
                "traj_len": torch.tensor(traj_len, dtype=torch.long),
                "weight": weight,
            })
            sample_keys.append({
                "traj_uid": traj_uid,
                "step_idx": step_idx,
                "global_row_idx": steps[step_idx]["global_row_idx"],
            })

    trunc_ratio = (sum(trunc) / len(trunc)) if trunc else 0.0
    print(f"[LHCA-BIDI] input_type={lhca_input_type} truncation-affected samples: {trunc_ratio}", flush=True)
    if future_stats:
        avg = {k: (sum(v) / len(v) if v else 0.0) for k, v in future_stats.items()}
        print(f"[LHCA-BIDI] future addition ratio per step: {avg}", flush=True)

    return samples, sample_keys


# =============================================================================
# Collate + mask
# =============================================================================

def pad_to_power2(max_len: int, cap: int = 8192) -> int:
    """Round up to the nearest power of 2, capped at `cap`.

    Padding to a fixed set of shapes keeps flex_attention's compiled kernels from
    recompiling on every new sequence length.
    """
    n = 1
    while n < max_len:
        n <<= 1
    return min(n, cap)


class LhcaCollator:
    """Pad to a power-of-2 length; emit loss_mask + seq_lens + traj_lens for the mask."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, samples: list) -> dict:
        batch_size = len(samples)
        max_len = pad_to_power2(max(s["input_ids"].size(0) for s in samples))

        input_ids = torch.full((batch_size, max_len), self.pad_token_id, dtype=torch.long)
        labels = torch.full((batch_size, max_len), -100, dtype=torch.long)
        loss_mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
        seq_lens = torch.zeros(batch_size, dtype=torch.long)
        traj_lens = torch.zeros(batch_size, dtype=torch.long)
        weights = torch.ones(batch_size, dtype=torch.float32)

        for i, sample in enumerate(samples):
            seq_len = sample["input_ids"].size(0)
            input_ids[i, :seq_len] = sample["input_ids"]
            loss_mask[i, :seq_len] = sample["loss_mask"]
            seq_lens[i] = seq_len
            traj_lens[i] = int(sample.get("traj_len", seq_len))
            weights[i] = sample.get("weight", 1.0)

            labels[i, :seq_len] = sample["input_ids"]
            labels[i, ~loss_mask[i]] = -100

        return {
            "input_ids": input_ids,
            "labels": labels,
            "loss_mask": loss_mask,
            "seq_lens": seq_lens,
            "traj_lens": traj_lens,
            "weights": weights,
        }


def build_block_mask(traj_lens, seq_lens, S: int):
    """The single LHCA-BIDI attention mask, for ALL input types.

    Per query q, key kv in row b:
      - traj query (q < traj_len): causal within traj  OR  ANY future token.
      - future query: future-only, causal.
      - never attend padding (kv >= seq_len).

    The `& kv_is_future` term on `future_q` prevents a label-leak relay — see the
    module docstring. Do not remove it.
    """
    from torch.nn.attention.flex_attention import create_block_mask

    def mask_mod(b, h, q_idx, kv_idx):
        # p+r = prompt+response

        # within seq length - base condition
        q_valid = q_idx < seq_lens[b]
        kv_valid = kv_idx < seq_lens[b]

        # q,k within the p+r
        q_is_traj = q_idx < traj_lens[b]
        kv_is_traj = kv_idx < traj_lens[b]

        # k of future is not trajectory but less than sequence length.
        kv_is_future = (~kv_is_traj) & kv_valid

        # Boolean to English:
        # If q,kv indices are valid, then attend if either traj_q condn
        # or future_q condn is true.
        # traj_q condn: if q is inside the p+r,  then two cases:
        #     kv is in future: attend always (every response tok fully attends to future)
        #     kv is in p+r: it should be causal (response shouldn't see tokens later in response)
        # future_q condn: if is not inside the p+r, (it is in the future)
        #    attend to future only and causally

        # TLDR; p+r queries attend causally to themselves and fully to future while future queries attend only causally to themselves.

        traj_q = q_is_traj & ((kv_is_traj & (kv_idx <= q_idx)) | kv_is_future)

        future_q = (~q_is_traj) & kv_is_future & (kv_idx <= q_idx)
        return q_valid & kv_valid & (traj_q | future_q)

    B = seq_lens.shape[0]
    return create_block_mask(mask_mod, B=B, H=None, Q_LEN=S, KV_LEN=S, device=seq_lens.device)
