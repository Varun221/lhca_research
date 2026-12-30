"""CPU checks of the LHCA-BIDI layout and block mask (warmup/inputs_bidi.py).

Run from the repo root: python -m pytest tests/test_bidi_mask.py   (or python tests/test_bidi_mask.py)
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from warmup.inputs_bidi import _assemble, build_block_mask  # noqa: E402

S = 32
TRAJ_LENS = torch.tensor([10, 20, 5, 31])
SEQ_LENS = torch.tensor([16, 32, 5, 31])


def dense_mask():
    """Token-level mask [B, S, S] from the mask_mod that the BlockMask carries."""
    bm = build_block_mask(TRAJ_LENS, SEQ_LENS, S)
    b = torch.arange(len(SEQ_LENS))[:, None, None]
    q = torch.arange(S)[None, :, None]
    kv = torch.arange(S)[None, None, :]
    return bm.mask_mod(b, torch.zeros_like(b), q, kv).expand(len(SEQ_LENS), S, S)


def test_mask_rules():
    m = dense_mask()
    for i, (tl, sl) in enumerate(zip(TRAJ_LENS.tolist(), SEQ_LENS.tolist())):
        for q in range(S):
            for kv in range(S):
                if q >= sl or kv >= sl:
                    expected = False
                elif q < tl:
                    expected = kv <= q or kv >= tl
                else:
                    expected = tl <= kv <= q
                assert bool(m[i, q, kv]) == expected, (i, q, kv)


def test_no_label_leak_through_layers():
    """Over any number of layers, no position can see the token it is trained to predict.

    Information flows kv -> q along every allowed edge, plus each position's own residual
    stream. A response position p predicts token p + 1, so p + 1 must not reach p.
    """
    m = dense_mask()
    for i, (tl, sl) in enumerate(zip(TRAJ_LENS.tolist(), SEQ_LENS.tolist())):
        reach = m[i, :sl, :sl].clone() | torch.eye(sl, dtype=torch.bool)
        for _ in range(sl):
            nxt = (reach.float() @ reach.float()) > 0
            if torch.equal(nxt, reach):
                break
            reach = nxt
        for p in range(min(tl, sl) - 1):
            assert not reach[p, p + 1], (i, p)


def test_assemble_layout_and_truncation():
    prompt, response, future, tail = list(range(100, 140)), [7, 8, 9], list(range(200, 230)), [1, 2, 3]
    ids, loss_mask, traj_len = _assemble(prompt, response, future, tail, max_length=4096)
    assert ids == prompt + response + future + tail
    assert traj_len == len(prompt) + len(response)
    assert [ids[j] for j in range(len(ids)) if loss_mask[j]] == response
    assert loss_mask.nonzero()[0].max() < traj_len

    # Future is trimmed from its end first, then the prompt from its start; the
    # response and the return summary (tail) are kept.
    for max_length in (60, 10):
        ids, loss_mask, traj_len = _assemble(prompt, response, future, tail, max_length=max_length)
        assert len(ids) == max_length
        assert ids[-len(tail):] == tail
        assert [ids[j] for j in range(len(ids)) if loss_mask[j]] == response
        assert loss_mask.nonzero()[0].max() < traj_len
    ids, _, traj_len = _assemble(prompt, response, future, tail, max_length=60)
    assert ids[: len(prompt)] == prompt and ids[traj_len:-len(tail)] == future[:60 - len(prompt) - 6]


if __name__ == "__main__":
    test_mask_rules()
    test_no_label_leak_through_layers()
    test_assemble_layout_and_truncation()
    print("OK")
