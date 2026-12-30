"""Helpers for offline LHCA adapter training (parquet IO, filtering, config inheritance).

The sequence build + collator live in warmup/inputs.py,
which is shared with the online worker; import from there. The LHCA layout uses ordinary
causal attention (flash_attention_2), so there is no custom-mask compile warmup here.
"""

import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf


def load_config_with_base(config_path, _seen=None):
    """Load a YAML config, resolving an optional `base:` chain (child overrides parent).

    A config may set `base: <path>` (relative to that config's OWN directory) to inherit
    from another. Chains are followed recursively, so a leaf can inherit an intermediate
    that itself inherits the root (e.g. model_7b/return_r.yaml -> train_0.yaml). The merge
    is OmegaConf's deep merge: scalars and LISTS in the child fully replace the parent's,
    nested dicts merge key-by-key. The `base` key is stripped from the returned config.
    """
    path = Path(config_path).resolve()
    _seen = _seen or set()
    if path in _seen:
        raise ValueError(f"circular config base chain at {path}")
    _seen.add(path)

    cfg = OmegaConf.load(path)
    base = cfg.pop("base", None)
    if base is None:
        return cfg
    parent = load_config_with_base(path.parent / base, _seen)
    return OmegaConf.merge(parent, cfg)


def seed_everything(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def read_parquet_nested(path: str, batch_size: int = 256) -> pd.DataFrame:
    """Read a parquet whose rows contain a large nested column (e.g. `steps`).

    pyarrow (>=14) raises "Nested data conversions not implemented for chunked array
    outputs" when a nested column is chunked (single big row-group + large nested
    list-of-struct). Reading in row batches keeps each batch single-chunk, then we
    concat. Falls back to plain pd.read_parquet if that path errors.
    """
    import pyarrow.parquet as pq
    try:
        pf = pq.ParquetFile(path)
        frames = [b.to_pandas() for b in pf.iter_batches(batch_size=batch_size)]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    except Exception:
        return pd.read_parquet(path)


def filter_trajectories(df: pd.DataFrame, len15_cap: float | None = None,
                        seed: int = 42) -> pd.DataFrame:
    """Cap failed max-length ("stuck") trajectories to `len15_cap` fraction of the data.

    A trajectory that ran to the step limit without succeeding carries little signal and
    these can dominate rollouts; capping them keeps the adapter from fitting mostly
    stuck episodes. The max-length threshold is taken from the data
    (`episode_length.max()`) rather than hardcoded to 15, so it works for any env/limit.
    """
    if len15_cap is None:
        return df

    is_stuck = (df["episode_length"] == df["episode_length"].max()) & (~df["success"])
    stuck_df = df[is_stuck]
    other_df = df[~is_stuck]

    max_stuck = int(len15_cap * len(df))
    if len(stuck_df) <= max_stuck:
        return df

    stuck_sampled = stuck_df.sample(n=max_stuck, random_state=seed)
    out = pd.concat([other_df, stuck_sampled]).reset_index(drop=True)
    print(f"Filtered from {len(df)} to {len(out)} for len15_cap: {len15_cap}")
    return out


def compute_traj_weight(episode_length: int,
                        traj_loss_reweight: float | None = None) -> float:
    """Loss weight for a trajectory: 1 / length^factor (shorter -> higher weight)."""
    if traj_loss_reweight is None:
        return 1.0
    return 1.0 / (episode_length ** traj_loss_reweight)
