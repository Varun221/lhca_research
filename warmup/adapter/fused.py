"""Fused chunked logit/log-prob computation - https://github.com/verl-project/verl/pull/5662

Avoids materializing the full (B, S, vocab) logits tensor (18.5 GB at bs8/8192 -> OOM).
Instead: the model returns hidden states (logits_to_keep=1 skips the lm_head projection),
and we compute log-probs of ONLY the target/loss tokens in vocab-chunks via a custom
autograd Function that never holds more than (chunk_size, vocab) at once.

Usage in the trainer:
    hidden = model(input_ids, attention_mask=attention_mask, use_cache=False,
                   output_hidden_states=True, logits_to_keep=1).hidden_states[-1]  # (B,S,H)
    # gather loss (response) positions only, then:
    lp, _ = fused_log_probs(sel_hidden, lm_weight, sel_target_ids, chunk_size=512)  # (N,)
    nll = -lp
"""

import torch


def _flpp_fwd(hidden_states, vocab_weights, input_ids, temperature=1.0):
    logits = (hidden_states @ vocab_weights.t()) / temperature
    orig_dtype = logits.dtype
    logits = logits.to(torch.float32)
    probs = logits.softmax(dim=-1)
    log_probs = logits.log_softmax(dim=-1)
    token_log_probs = log_probs.gather(-1, input_ids.unsqueeze(-1)).squeeze(-1)
    entropy = torch.logsumexp(logits, dim=-1) - torch.sum(probs * logits, dim=-1)
    return token_log_probs.to(orig_dtype), entropy.to(orig_dtype)


def _flpp_bwd(dlog_probs, dentropy, hidden_states, vocab_weights, input_ids, temperature=1.0):
    logits = (hidden_states @ vocab_weights.t()) / temperature
    orig_dtype = logits.dtype
    logits = logits.to(torch.float32)
    probs = logits.softmax(dim=-1)
    dlogits = 0
    if dlog_probs is not None:
        one_hot = torch.zeros_like(logits).scatter_(-1, input_ids.unsqueeze(-1), 1)
        dlogits = dlogits + dlog_probs.to(torch.float32).unsqueeze(-1) * (one_hot - probs)
    if dentropy is not None:
        log_probs = logits.log_softmax(dim=-1)
        entropy = torch.logsumexp(logits, dim=-1) - torch.sum(probs * logits, dim=-1)
        dlogits = dlogits + probs * (log_probs + entropy.unsqueeze(-1)) * (-dentropy.unsqueeze(-1))
    dlogits = dlogits.to(orig_dtype) / temperature
    dhidden = dlogits @ vocab_weights
    dvocab = dlogits.t() @ hidden_states
    return dhidden, dvocab


class _FusedLinearForPPOFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, vocab_weights, input_ids, temperature=1.0, chunk_size=512):
        ctx.set_materialize_grads(False)
        orig_ndim = hidden_states.ndim
        assert orig_ndim in (2, 3)
        orig_batch_size = -1
        if orig_ndim == 3:
            orig_batch_size = hidden_states.shape[0]
            hidden_states = hidden_states.flatten(0, 1)
            input_ids = input_ids.flatten(0, 1)
        T = hidden_states.shape[0]
        req = hidden_states.requires_grad or vocab_weights.requires_grad
        log_probs = hidden_states.new_zeros(T, requires_grad=req)
        entropy = hidden_states.new_zeros(T, requires_grad=req)
        for cs in range(0, T, chunk_size):
            ce = min(cs + chunk_size, T)
            clp, cen = _flpp_fwd(hidden_states[cs:ce], vocab_weights, input_ids[cs:ce], temperature)
            log_probs[cs:ce] = clp
            entropy[cs:ce] = cen
        if orig_ndim == 3:
            log_probs = log_probs.view(orig_batch_size, -1)
            entropy = entropy.view(orig_batch_size, -1)
        ctx.save_for_backward(hidden_states, vocab_weights, input_ids)
        ctx.orig_batch_size = orig_batch_size
        ctx.orig_ndim = orig_ndim
        ctx.temperature = temperature
        ctx.chunk_size = chunk_size
        return log_probs, entropy

    @staticmethod
    def backward(ctx, dlog_probs, dentropy):
        hidden_states, vocab_weights, input_ids = ctx.saved_tensors
        orig_ndim = ctx.orig_ndim
        chunk_size = ctx.chunk_size
        temperature = ctx.temperature
        if orig_ndim == 3:
            if dlog_probs is not None:
                dlog_probs = dlog_probs.flatten()
            if dentropy is not None:
                dentropy = dentropy.flatten()
        T = hidden_states.shape[0]
        dhidden = torch.zeros_like(hidden_states) if hidden_states.requires_grad else None
        dvocab = torch.zeros_like(vocab_weights) if vocab_weights.requires_grad else None
        for cs in range(0, T, chunk_size):
            ce = min(cs + chunk_size, T)
            cdlp = dlog_probs[cs:ce] if dlog_probs is not None else None
            cden = dentropy[cs:ce] if dentropy is not None else None
            h, v = _flpp_bwd(cdlp, cden, hidden_states[cs:ce], vocab_weights, input_ids[cs:ce], temperature)
            if dhidden is not None:
                dhidden[cs:ce] += h
            if dvocab is not None:
                dvocab += v
        if orig_ndim == 3 and dhidden is not None:
            dhidden = dhidden.view(ctx.orig_batch_size, -1, hidden_states.shape[-1])
        return dhidden, dvocab, None, None, None


def fused_log_probs(hidden_states, vocab_weights, input_ids, temperature=1.0, chunk_size=512):
    """Chunked log p(input_ids | hidden_states @ vocab_weights.T). Returns (log_probs, entropy).

    hidden_states: (N, H) or (B, S, H); input_ids: matching (N,) or (B, S).
    Never materializes more than (chunk_size, vocab) logits.
    """
    return _FusedLinearForPPOFunction.apply(
        hidden_states, vocab_weights, input_ids.to(torch.int64), temperature, chunk_size
    )
