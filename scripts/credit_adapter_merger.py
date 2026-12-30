"""
Merge the FSDP-sharded credit adapter (actor/credit_adapter/model_world_size_N_rank_K.pt) into a portable format.

The online LHCA / iStar worker saves the credit adapter per rank as DTensor shards (see
FSDPWorker._save_credit_adapter). Two layouts exist:
  - LoRA adapter (default): only the lora_A / lora_B tensors of a PEFT model built on the actor.
    Written as a standard PEFT adapter dir (adapter_model.safetensors + adapter_config.json), loadable with
    PeftModel.from_pretrained(<merged actor>, target_dir). The base the adapter runs on is the actor of the same
    checkpoint (the adapter's base weights are re-synced from the actor every step).
  - Full model (iStar / PRIME PRM): every parameter of a standalone causal LM.
    Written as a HF model dir (bf16 safetensors + config + tokenizer), using the actor's config and tokenizer.

Optimizer shards (optim_world_size_*) are ignored.

```sh
python scripts/credit_adapter_merger.py \
    --local_dir runs/<env>/<run>/checkpoints/global_step_150/actor/credit_adapter \
    --target_dir /path/to/merged_credit_adapter \
    --base_model /path/to/merged_actor
```
"""

import argparse
import glob
import json
import os
import re
import shutil

import torch
from peft import LoraConfig, TaskType
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from torch.distributed.tensor import DTensor
except ImportError:
    from torch.distributed._tensor import DTensor


def load_and_merge(local_dir):
    """Concatenate each key's local shards along its Shard dim; returns {key: full tensor}."""
    files = glob.glob(os.path.join(local_dir, "model_world_size_*_rank_*.pt"))
    if not files:
        raise FileNotFoundError(f"No model_world_size_*_rank_*.pt in {local_dir}")
    world_size = int(re.search(r"model_world_size_(\d+)_rank_", files[0]).group(1))
    assert len(files) == world_size, f"expected {world_size} shards, found {len(files)}"
    shards = [torch.load(os.path.join(local_dir, f"model_world_size_{world_size}_rank_{r}.pt"), map_location="cpu", weights_only=False) for r in range(world_size)]

    merged = {}
    for key in shards[0]:
        first = shards[0][key]
        if not isinstance(first, DTensor):
            merged[key] = first
            continue
        assert len(first.placements) == 1, f"{key}: only 1-D FSDP meshes are supported, got {first.placements}"
        placement = first.placements[0]
        if placement.is_replicate():
            merged[key] = first._local_tensor
        elif placement.is_shard():
            merged[key] = torch.cat([s[key]._local_tensor for s in shards], dim=placement.dim).contiguous()
        else:
            raise NotImplementedError(f"{key}: unsupported placement {placement}")
        assert merged[key].shape == first.shape, f"{key}: merged {tuple(merged[key].shape)} != global {tuple(first.shape)}"
    return merged, world_size


def save_lora(merged, target_dir, base_model, lora_alpha):
    """PEFT on-disk format: drop the adapter name ('.default') from the keys."""
    state = {k.replace(".lora_A.default.", ".lora_A.").replace(".lora_B.default.", ".lora_B."): v for k, v in merged.items()}
    ranks = {v.shape[0] for k, v in state.items() if ".lora_A." in k}
    assert len(ranks) == 1, f"mixed LoRA ranks {ranks}"
    target_modules = sorted({k.split(".lora_")[0].split(".")[-1] for k in state})
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=ranks.pop(),
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        target_modules=target_modules,
        bias="none",
        base_model_name_or_path=base_model,
    )
    os.makedirs(target_dir, exist_ok=True)
    save_file(state, os.path.join(target_dir, "adapter_model.safetensors"))
    config.save_pretrained(target_dir)
    # LoraConfig keeps target_modules as a set; write it sorted so repeated merges give identical files.
    cfg_path = os.path.join(target_dir, "adapter_config.json")
    cfg = json.load(open(cfg_path))
    cfg["target_modules"] = sorted(cfg["target_modules"])
    json.dump(cfg, open(cfg_path, "w"), indent=2, sort_keys=True)
    print(f"Saved LoRA adapter ({len(state)} tensors, r={config.r}, alpha={lora_alpha}, modules={target_modules}) to {target_dir}")


def save_full(merged, target_dir, hf_config_dir):
    config = AutoConfig.from_pretrained(hf_config_dir)
    model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16)
    missing, unexpected = model.load_state_dict({k: v.bfloat16() for k, v in merged.items()}, strict=False)
    missing = [k for k in missing if not (k == "lm_head.weight" and config.tie_word_embeddings)]
    assert not missing and not unexpected, f"missing {missing} unexpected {unexpected}"
    model.save_pretrained(target_dir)
    AutoTokenizer.from_pretrained(hf_config_dir).save_pretrained(target_dir)
    gen = os.path.join(hf_config_dir, "generation_config.json")
    if os.path.exists(gen):
        shutil.copy(gen, target_dir)
    print(f"Saved full credit model ({len(merged)} tensors) to {target_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local_dir", required=True, help="actor/credit_adapter dir with model_world_size_*_rank_*.pt")
    ap.add_argument("--target_dir", required=True)
    ap.add_argument("--base_model", default=None, help="merged actor dir, recorded as the LoRA adapter's base model")
    ap.add_argument("--lora_alpha", type=int, default=64, help="lhca_lora_alpha used in training")
    args = ap.parse_args()

    merged, world_size = load_and_merge(args.local_dir)
    print(f"Merged {len(merged)} tensors from {world_size} shards")
    if any(".lora_" in k for k in merged):
        assert all(".lora_" in k for k in merged), "mixed LoRA and non-LoRA tensors"
        save_lora(merged, args.target_dir, args.base_model, args.lora_alpha)
    else:
        save_full(merged, args.target_dir, os.path.dirname(os.path.abspath(args.local_dir)))


if __name__ == "__main__":
    main()
