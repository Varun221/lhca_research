"""Benchmark the online LHCA credit pass (adapter refresh + scoring) on dummy data.

Models are randomly initialised from the Qwen2.5 configs (no checkpoint is loaded) and the
samples are random token ids, so only wall time is meaningful.

Variants (one per run):
  current         mirrors compute_lhca_log_probs in verl/workers/fsdp_workers.py: separate FSDP
                  LoRA model (all-linear, r=32), full actor->adapter weight sync per step,
                  power-of-2 padded micro-batches, gradient checkpointing, an optimizer step
                  per micro-batch, then a separate no-grad scoring pass at 2x micro-batch.
  efficient       LoRA shares the GPU-resident base (no sync, no CPU offload), packed varlen
                  micro-batches with a token budget, one forward+backward per sample whose
                  forward also yields log h, one optimizer step.
  efficient_rescore  as efficient, plus a separate packed no-grad scoring pass (log h at the
                  post-update weights, the current semantics).
  score_only      one packed no-grad forward of the base model (the cost of HCAPO-style
                  scoring on the same tokens).

Launch: torchrun --nproc_per_node=8 benchmark/bench_lhca.py --model 1.5b --future o_T --variant current
"""

import argparse
import json
import os
import time
import types

import numpy as np
import torch
import torch.distributed as dist
from peft import LoraConfig, TaskType, get_peft_model
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import CPUOffload, MixedPrecision
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from transformers import AutoConfig, AutoModelForCausalLM

from warmup.inputs import LhcaCollator
from verl.utils.experimental.torch_functional import FusedLinearForPPO
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.fsdp_utils import get_fsdp_wrap_policy, load_fsdp_model_to_gpu, offload_fsdp_model_to_cpu

MODELS = {"1.5b": "Qwen/Qwen2.5-1.5B-Instruct", "3b": "Qwen/Qwen2.5-3B-Instruct", "7b": "Qwen/Qwen2.5-7B-Instruct"}
# Total sequence length range [future | prompt_t | response_t] and response (loss) length range.
LENGTHS = {"o_T": (600, 2300), "tau": (900, 4096)}
RESPONSE = (20, 120)


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--future", choices=LENGTHS, required=True)
    p.add_argument("--variant", choices=["current", "efficient", "efficient_rescore", "score_only", "hcapo_current", "efficient_perstep"], required=True)
    p.add_argument("--n_global", type=int, default=1024)
    p.add_argument("--mb", type=int, default=4, help="samples per micro-batch for current, hcapo_current and efficient_perstep")
    p.add_argument("--param_offload", type=int, default=0, help="current: lhca_param_offload (and actor offload)")
    p.add_argument("--tokens", type=int, default=16384, help="efficient: token budget per packed micro-batch")
    p.add_argument("--ckpt", type=int, default=1, help="efficient: gradient checkpointing")
    p.add_argument("--iters", type=int, default=3, help="first iteration is warm-up and not reported")
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.jsonl"))
    return p.parse_args()


def make_samples(n, future, seed, vocab):
    rng = np.random.default_rng(seed)
    lo, hi = LENGTHS[future]
    samples = []
    for _ in range(n):
        length = int(rng.integers(lo, hi + 1))
        resp = int(rng.integers(*RESPONSE))
        ids = torch.from_numpy(rng.integers(0, vocab, size=length)).long()
        loss_mask = torch.zeros(length, dtype=torch.bool)
        loss_mask[-resp:] = True
        samples.append({"input_ids": ids, "loss_mask": loss_mask, "weight": 1.0})
    return samples


def sync():
    torch.cuda.synchronize()
    dist.barrier()


def build_lora(path, ckpt, fused_compile):
    cfg = AutoConfig.from_pretrained(path, attn_implementation="flash_attention_2")
    model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16)
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=32, lora_alpha=64,
                                             target_modules="all-linear", bias="none"))
    for p in model.parameters():
        if p.dtype == torch.float32:
            p.data = p.data.to(torch.bfloat16)
    if ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    fused = FusedLinearForPPO(chunk_size=512)
    causal_lm = model.base_model.model

    def _trunk_call(input_ids, attention_mask, position_ids):
        return causal_lm.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)[0]

    trunk = torch.compile(_trunk_call, dynamic=True) if fused_compile else _trunk_call

    def _forward(self, input_ids=None, attention_mask=None, labels=None, position_ids=None, **kw):
        hidden = trunk(input_ids, attention_mask, position_ids)
        shift_labels = labels[:, 1:].contiguous()
        safe_ids = shift_labels.clone()
        safe_ids[safe_ids == -100] = 0
        log_probs, _ = fused(hidden_states=hidden[:, :-1, :].contiguous(), vocab_weights=self.lm_head.weight,
                             input_ids=safe_ids, temperature=1.0)
        return (-log_probs).masked_fill(shift_labels == -100, 0.0)

    causal_lm.forward = types.MethodType(_forward, causal_lm)
    return model


def wrap(model, mesh, offload, mixed=None):
    return FSDP(model, cpu_offload=CPUOffload(offload_params=True) if offload else None, use_orig_params=True,
                auto_wrap_policy=get_fsdp_wrap_policy(module=model, config=None, is_lora=True),
                device_id=torch.cuda.current_device(), device_mesh=mesh,
                mixed_precision=mixed, sync_module_states=False, forward_prefetch=False)


def pack(samples, budget):
    """Greedy packing into micro-batches of at most `budget` tokens (one sequence per row)."""
    batches, cur, used = [], [], 0
    for s in samples:
        n = s["input_ids"].size(0)
        if cur and used + n > budget:
            batches.append(cur)
            cur, used = [], 0
        cur.append(s)
        used += n
    if cur:
        batches.append(cur)
    return batches


def collate_packed(mb, device):
    ids = torch.cat([s["input_ids"] for s in mb])
    labels = ids.clone()
    labels[~torch.cat([s["loss_mask"] for s in mb])] = -100
    # Never score across a sequence boundary: the first token of each sequence is not a label.
    starts = np.cumsum([0] + [s["input_ids"].size(0) for s in mb[:-1]])
    labels[torch.as_tensor(starts)] = -100
    pos = torch.cat([torch.arange(s["input_ids"].size(0)) for s in mb])
    seg = torch.cat([torch.full((s["input_ids"].size(0),), i) for i, s in enumerate(mb)])
    return ids[None].to(device), labels[None].to(device), pos[None].to(device), seg.to(device)


def per_seq(nll, seg, n):
    shift_seg = seg[1:]
    return torch.zeros(n, device=nll.device, dtype=torch.float32).index_add_(0, shift_seg, nll[0].float())


def build_actor(path, mesh, offload):
    cfg = AutoConfig.from_pretrained(path, attn_implementation="flash_attention_2")
    actor = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float32)
    actor = FSDP(actor, use_orig_params=False, device_id=torch.cuda.current_device(), device_mesh=mesh,
                 auto_wrap_policy=get_fsdp_wrap_policy(module=actor, config=None),
                 mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                                                buffer_dtype=torch.float32), sync_module_states=False)
    if offload:
        offload_fsdp_model_to_cpu(actor)
    return actor


def run_hcapo_current(args, path, mesh, samples, device):
    actor = build_actor(path, mesh, args.param_offload)

    def one_iter():
        sync(); t0 = time.perf_counter()
        if args.param_offload:
            load_fsdp_model_to_gpu(actor)
        actor.eval()
        with torch.no_grad():
            for start in range(0, len(samples), args.mb):
                mb = samples[start:start + args.mb]
                ids, labels, pos, seg = collate_packed(mb, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = actor(input_ids=ids, position_ids=pos, use_cache=False).logits
                lp = logprobs_from_logits(logits[0, :-1], ids[0, 1:])
                per_seq((lp * (labels[0, 1:] != -100))[None], seg, len(mb)).cpu()
                del logits, lp
        if args.param_offload:
            offload_fsdp_model_to_cpu(actor)
        sync()
        return {"sync": 0.0, "train": 0.0, "score": time.perf_counter() - t0}

    return one_iter


def run_current(args, path, mesh, samples, device):
    actor = build_actor(path, mesh, args.param_offload)

    lhca = wrap(build_lora(path, ckpt=1, fused_compile=True), mesh, args.param_offload)
    names_clean = {n.replace("_fsdp_wrapped_module.", ""): n for n, _ in lhca.named_parameters()}
    opt = torch.optim.AdamW([p for p in lhca.parameters() if p.requires_grad], lr=1e-5, weight_decay=0.01)
    if args.param_offload:
        offload_fsdp_model_to_cpu(lhca)
    collator = LhcaCollator(pad_token_id=0)
    mb = args.mb

    def one_iter():
        t = {}
        sync(); t0 = time.perf_counter()
        if args.param_offload:
            load_fsdp_model_to_gpu(actor)
            load_fsdp_model_to_gpu(lhca)
        with FSDP.summon_full_params(actor, writeback=False, offload_to_cpu=True):
            actor_state = {n.replace("_fsdp_wrapped_module.", ""): p.detach() for n, p in actor.named_parameters()}
            lhca_state = {}
            for name, param in actor_state.items():
                base = "base_model.model." + name.replace(".weight", ".base_layer.weight").replace(".bias", ".base_layer.bias")
                direct = "base_model.model." + name
                if base in names_clean:
                    lhca_state[names_clean[base]] = param
                elif direct in names_clean:
                    lhca_state[names_clean[direct]] = param
            lhca.load_state_dict(lhca_state, strict=False)
            del actor_state, lhca_state
        if args.param_offload:
            offload_fsdp_model_to_cpu(actor)
        sync(); t["sync"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        lhca.train()
        opt.zero_grad()
        for start in range(0, len(samples), mb):
            b = collator(samples[start:start + mb])
            ids, labels, attn = b["input_ids"].to(device), b["labels"].to(device), b["attention_mask"].to(device)
            dist.barrier()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                nll = lhca(input_ids=ids, attention_mask=attn, labels=labels)
                mask = (labels[:, 1:] != -100).float()
                (nll * mask).sum(1).detach().cpu()
                ((nll * mask).sum() / mask.sum()).backward()
            opt.step()
            opt.zero_grad()
            torch.cuda.empty_cache()
        sync(); t["train"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        lhca.eval()
        with torch.no_grad():
            for start in range(0, len(samples), 2 * mb):
                b = collator(samples[start:start + 2 * mb])
                ids, labels, attn = b["input_ids"].to(device), b["labels"].to(device), b["attention_mask"].to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    nll = lhca(input_ids=ids, attention_mask=attn, labels=labels)
                ((nll * (labels[:, 1:] != -100).float()).sum(1)).cpu()
                torch.cuda.empty_cache()
        sync(); t["score"] = time.perf_counter() - t0
        if args.param_offload:
            offload_fsdp_model_to_cpu(lhca)
        return t

    return one_iter


def run_packed(args, path, mesh, samples, device):
    variant = args.variant
    model = build_lora(path, ckpt=args.ckpt and variant != "score_only", fused_compile=False)
    model = wrap(model, mesh, offload=False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5, weight_decay=0.01)
    if variant == "efficient_perstep":
        batches = [samples[i:i + args.mb] for i in range(0, len(samples), args.mb)]
    else:
        batches = pack(samples, args.tokens)
    # Every rank must run the same number of FSDP forwards; pad with loss-free dummy batches.
    count = torch.tensor([len(batches)], device=device)
    dist.all_reduce(count, op=dist.ReduceOp.MAX)
    dummy = {"input_ids": torch.zeros(128, dtype=torch.long), "loss_mask": torch.zeros(128, dtype=torch.bool)}
    batches += [[dummy]] * (int(count) - len(batches))

    def score_pass():
        model.eval()
        with torch.no_grad():
            for mb in batches:
                ids, labels, pos, seg = collate_packed(mb, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    nll = model(input_ids=ids, labels=labels, position_ids=pos)
                per_seq(nll * (labels[:, 1:] != -100), seg, len(mb)).cpu()

    def one_iter():
        t = {"sync": 0.0}
        if variant == "score_only":
            sync(); t0 = time.perf_counter()
            with model.disable_adapter() if hasattr(model, "disable_adapter") else torch.no_grad():
                score_pass()
            sync(); t["score"] = time.perf_counter() - t0
            t["train"] = 0.0
            return t
        sync(); t0 = time.perf_counter()
        model.train()
        opt.zero_grad()
        total = sum(int(s["loss_mask"].sum()) for s in samples)
        for mb in batches:
            ids, labels, pos, seg = collate_packed(mb, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                nll = model(input_ids=ids, labels=labels, position_ids=pos)
                mask = (labels[:, 1:] != -100).float()
                per_seq((nll * mask).detach(), seg, len(mb)).cpu()
                if variant == "efficient_perstep":
                    ((nll * mask).sum() / mask.sum()).backward()
                else:
                    ((nll * mask).sum() / total).backward()
            if variant == "efficient_perstep":
                opt.step()
                opt.zero_grad()
        if variant != "efficient_perstep":
            opt.step()
            opt.zero_grad()
        sync(); t["train"] = time.perf_counter() - t0
        t["score"] = 0.0
        if variant in ("efficient_rescore", "efficient_perstep"):
            t0 = time.perf_counter()
            score_pass()
            sync(); t["score"] = time.perf_counter() - t0
        return t

    return one_iter


def main():
    args = parse()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.cuda.current_device()
    mesh = init_device_mesh("cuda", (world,))
    path = MODELS[args.model]
    vocab = AutoConfig.from_pretrained(path).vocab_size
    samples = make_samples(args.n_global // world, args.future, seed=1000 + rank, vocab=vocab)

    runner = {"current": run_current, "hcapo_current": run_hcapo_current}.get(args.variant, run_packed)
    one_iter = runner(args, path, mesh, samples, device)
    times = []
    for i in range(args.iters):
        t = one_iter()
        if rank == 0:
            print(f"[bench] iter {i}: " + " ".join(f"{k}={v:.2f}s" for k, v in t.items()), flush=True)
        times.append(t)
    keep = times[1:]
    res = {k: float(np.mean([t[k] for t in keep])) for k in keep[0]}
    res["total"] = res["sync"] + res["train"] + res["score"]
    res["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    if rank == 0:
        row = {**vars(args), "world": world, "samples_per_rank": len(samples),
               "tokens_per_rank": int(sum(s["input_ids"].size(0) for s in samples)), **res}
        row.pop("out")
        with open(args.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print("[bench] " + json.dumps(row), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
