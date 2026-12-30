"""Compile warmup for the LHCA-BIDI offline adapter trainer. Parquet IO, filtering and config
helpers are shared with the causal trainer in warmup/adapter/utils.py."""

import torch


def warmup_lhca_model(model, batch_sizes, max_length=8192, backward=False):
    """Pre-compile the flex_attention kernels for every (batch, power-of-2 length) shape.

    flex_attention requires torch.compile on torch 2.6, and dynamic shapes hit an
    inductor SymInt lowering error — so every shape the training loop will see must be
    compiled up front. Uses the SHARED mask, so warmup matches the real forward.
    """
    from warmup.inputs_bidi import build_block_mask

    if isinstance(batch_sizes, int):
        batch_sizes = [batch_sizes]

    print("Warming up torch.compile for flex attention...")
    for bs in set(batch_sizes):
        for sl in [512, 1024, 2048, 4096, 8192]:
            if sl > max_length:
                continue
            print(f"  Warmup: bs={bs}, sl={sl}")
            dummy_ids = torch.zeros(bs, sl, dtype=torch.long, device="cuda")
            dummy_seq_lens = torch.full((bs,), sl, dtype=torch.long, device="cuda")
            dummy_traj_lens = torch.full((bs,), sl // 2, dtype=torch.long, device="cuda")
            block_mask = build_block_mask(dummy_traj_lens, dummy_seq_lens, sl)
            with torch.no_grad():
                model(input_ids=dummy_ids, attention_mask=block_mask)
            if backward:
                out = model(input_ids=dummy_ids, attention_mask=block_mask)
                out.logits.sum().backward()
                model.zero_grad()
    torch.cuda.empty_cache()
    print("Warmup complete.")
