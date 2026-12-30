"""
Offline LHCA adapter trainer.

Learns a LoRA adapter h(a_t | s_t, future) — the hindsight action probability the
online LHCA/LHCAPO step queries. A compact return summary `return_r` (success + reward +
#turns) is ALWAYS part of the future; `data.input_type` picks what precedes it:

    return_r    future = return_r only
    o_final     future = final-state observation + return_r
    full_traj   future = the actual subsequent turns + return_r

Under the shared mask, response_t attends its causal prefix PLUS all of the future
segment; CE on response_t tokens trains h. The sequence build, collator and mask are
imported from warmup/inputs_bidi.py — the SAME module the
online worker uses, so the adapter is trained on exactly the bytes it will be scored on.

DDP + cosine schedule + flex_attention (compiled, static shapes) + fused-logits NLL
(no full (B,S,V) logits materialized).

Launch with trainer_launch.sh for proper logging.
"""

from datetime import timedelta
import logging
import math
import os
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["NCCL_TIMEOUT"] = "3600000"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.expanduser("~/.inductor_cache")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch._dynamo
import torch._inductor
torch._dynamo.config.cache_size_limit = 64
# Force STATIC-shape recompiles: with automatic dynamic shapes on, a new seq-length at val time
# makes flex_attention's sparse block-mask num_blocks a symbolic Relational that inductor cannot
# lower ("cannot determine truth value of Relational", flex_attention.py:create_num_blocks_fake).
# Recompiling per shape is cheap here (few power-of-2 buckets) and avoids the crash.
torch._dynamo.config.automatic_dynamic_shapes = False
torch._dynamo.config.assume_static_by_default = True
torch._inductor.config.max_autotune = True
torch._inductor.config.max_autotune_gemm = False
torch._inductor.config.max_autotune_gemm_backends = "ATEN"

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer
from omegaconf import OmegaConf
from peft import LoraConfig, get_peft_model
from tqdm.auto import tqdm
import wandb

from warmup.adapter_bidi.data import LhcaDataset
from warmup.adapter.fused import fused_log_probs
from warmup.adapter.utils import seed_everything
from warmup.inputs_bidi import LhcaCollator, build_block_mask


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, min_lr_ratio):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return current_step / max(1, num_warmup_steps)
        progress = (current_step - num_warmup_steps) / max(1, num_training_steps - num_warmup_steps)
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def _lm_head_weight(model):
    """Tied output embedding / lm_head weight (V, H) of the (possibly PEFT/DDP-wrapped) base."""
    m = model.module if hasattr(model, "module") else model   # unwrap DDP
    base = m.get_base_model() if hasattr(m, "get_base_model") else m  # unwrap PEFT
    return base.get_output_embeddings().weight


def _forward_per_token_nll(model, input_ids, block_mask, labels, lm_weight):
    """Return per-token NLL of shape (B, S-1), -100 labels contribute 0.

    Chunked target-token log-probs from hidden states (no full (B,S,V) logits
    materialized). Only loss (label != -100) positions are scored; others are 0.
    """
    shift_labels = labels[:, 1:].contiguous()            # (B, S-1)
    hs = model(input_ids=input_ids, attention_mask=block_mask, use_cache=False,
               output_hidden_states=True, logits_to_keep=1).hidden_states[-1]  # (B, S, H)
    shift_hidden = hs[:, :-1, :].contiguous()            # predicts token t+1
    loss_pos = shift_labels != -100                      # (B, S-1)
    per_token_nll = shift_labels.new_zeros(shift_labels.shape, dtype=shift_hidden.dtype)
    if loss_pos.any():
        sel_h = shift_hidden[loss_pos]                   # (N, H)
        sel_tgt = shift_labels[loss_pos]                 # (N,)
        lp, _ = fused_log_probs(sel_h, lm_weight, sel_tgt, chunk_size=512)
        per_token_nll[loss_pos] = (-lp).to(per_token_nll.dtype)
    return per_token_nll


def validate(model, val_dataloader, lm_weight, prefix='Val'):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        pbar = tqdm(val_dataloader, total=len(val_dataloader), desc=prefix, disable=not is_main_process())
        for batch in pbar:
            input_ids = batch["input_ids"].cuda()
            labels = batch["labels"].cuda()
            traj_lens = batch["traj_lens"].cuda()
            seq_lens = batch["seq_lens"].cuda()
            S = input_ids.size(1)
            block_mask = build_block_mask(traj_lens, seq_lens, S)

            per_token_nll = _forward_per_token_nll(model, input_ids, block_mask, labels, lm_weight)
            shift_labels = labels[:, 1:].contiguous()
            num_valid = (shift_labels != -100).sum().item()
            if num_valid == 0:
                continue
            token_mask = (shift_labels != -100).float()
            loss = (per_token_nll * token_mask).sum() / token_mask.sum()
            total_loss += loss.item() * num_valid
            total_tokens += num_valid
    model.train()

    if dist.is_initialized():
        stats = torch.tensor([total_loss, total_tokens], device="cuda")
        dist.all_reduce(stats)
        total_loss, total_tokens = stats[0].item(), int(stats[1].item())
    return total_loss / max(total_tokens, 1), total_tokens


def train(cfg):
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > 1:
        dist.init_process_group("nccl", timeout=timedelta(hours=1))
        torch.cuda.set_device(local_rank)

    seed_everything(cfg.get("seed", 42) + local_rank)

    run_name = cfg.logging.get("run_name", None)
    if run_name:
        output_dir = Path(cfg.logging.output_dir) / run_name
    else:
        from datetime import datetime
        output_dir = Path(cfg.logging.output_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    if is_main_process():
        output_dir.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, output_dir / "config.yaml")

    log = logging.getLogger("lhca_v2")
    log.setLevel(logging.INFO)
    if is_main_process() and not log.handlers:
        log.addHandler(logging.StreamHandler())

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.model_path, torch_dtype=torch.bfloat16, attn_implementation="flex_attention",
    )
    target_modules = cfg.model.get("target_modules", "all-linear")
    if not isinstance(target_modules, str):
        target_modules = list(target_modules)
    lora_config = LoraConfig(
        r=cfg.model.lora_rank, lora_alpha=cfg.model.lora_alpha, target_modules=target_modules,
        lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if is_main_process():
        model.print_trainable_parameters()
    model = model.to(local_rank)

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])
    log.info(f"Rank {local_rank}/{world_size} ready")
    raw_model = model.module if world_size > 1 else model
    # lm_head weight for the fused path (grab post-DDP-wrap; requires_grad False = frozen base)
    lm_weight = _lm_head_weight(model)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay,
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.model_path)

    train_files = list(cfg.data.train_files)
    assert train_files, "No train_files specified in config"
    lhca_input_type = cfg.data.get("input_type", "o_final")
    if is_main_process():
        log.info(f"LHCA input_type: {lhca_input_type}")
    dataset = LhcaDataset(
        train_files, tokenizer, lhca_input_type, max_length=cfg.data.max_length,
        len15_cap=cfg.data.get("len15_cap", None),
        traj_loss_reweight=cfg.data.get("traj_loss_reweight", None),
        max_anchor_chars=cfg.data.get("max_anchor_chars", 2000),
        future_start=cfg.data.get("future_start", 0),
    )
    if is_main_process():
        log.info(f"Dataset size: {len(dataset)} samples from {len(train_files)} files")

    collator = LhcaCollator(pad_token_id=tokenizer.pad_token_id)
    train_sampler = DistributedSampler(dataset, shuffle=True) if world_size > 1 else None
    train_dataloader = DataLoader(
        dataset, batch_size=cfg.data.batch_size, shuffle=(train_sampler is None),
        num_workers=cfg.data.num_workers, pin_memory=True, collate_fn=collator, sampler=train_sampler,
    )

    val_dataloaders = []
    val_files = list(cfg.data.get("val_files", []) or [])
    val_batch_size = cfg.data.get("val_batch_size", cfg.data.batch_size)
    for vf in val_files:
        val_dataset = LhcaDataset(
            [vf], tokenizer, lhca_input_type, max_length=cfg.data.max_length,
            max_anchor_chars=cfg.data.get("max_anchor_chars", 2000),
            future_start=cfg.data.get("future_start", 0),
        )
        val_sampler = DistributedSampler(val_dataset, shuffle=False) if world_size > 1 else None
        val_dataloaders.append(DataLoader(
            val_dataset, batch_size=val_batch_size, shuffle=False,
            num_workers=cfg.data.num_workers, pin_memory=True, collate_fn=collator, sampler=val_sampler,
        ))
        if is_main_process():
            log.info(f"Val set {len(val_dataloaders)-1}: {len(val_dataset)} samples from {vf}")

    steps_per_epoch = math.ceil(len(train_dataloader) / cfg.training.grad_accum_steps)
    total_steps = steps_per_epoch * cfg.training.num_epochs
    warmup_steps = int(cfg.training.warmup_ratio * total_steps)
    min_lr_ratio = cfg.training.min_lr / cfg.training.lr
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps, min_lr_ratio)
    if is_main_process():
        log.info(f"Schedule: {warmup_steps} warmup, {total_steps} total steps, min_lr_ratio={min_lr_ratio:.4f}")

    use_wandb = cfg.logging.get("use_wandb", True)
    if is_main_process() and use_wandb:
        wandb.init(project=cfg.logging.wandb_project, name=cfg.logging.wandb_run_name,
                   config=OmegaConf.to_container(cfg))

    model.train()
    global_step = 0

    if not cfg.logging.get("skip_initial_eval", False):
        tl0, tt0 = validate(model, train_dataloader, lm_weight, prefix='Initial Train')
        if is_main_process():
            log.info(f"[init] train_loss={tl0:.4f} tokens={tt0}")
            if use_wandb:
                wandb.log({"train/loss": tl0}, step=0)
        for vi, vdl in enumerate(val_dataloaders):
            vl0, vt0 = validate(model, vdl, lm_weight, prefix=f'Val_{vi}')
            if is_main_process():
                log.info(f"[init] val_{vi}_loss={vl0:.4f} tokens={vt0}")
                if use_wandb:
                    wandb.log({f"val/loss_{vi}": vl0}, step=0)

    for epoch in range(cfg.training.num_epochs):
        if train_sampler:
            train_sampler.set_epoch(epoch)
        pbar = tqdm(train_dataloader, total=len(train_dataloader), desc=f'Epoch {epoch}', disable=not is_main_process())
        for batch_idx, batch in enumerate(pbar):
            input_ids = batch["input_ids"].cuda()
            labels = batch["labels"].cuda()
            sample_weights = batch["weights"].cuda()
            traj_lens = batch["traj_lens"].cuda()
            seq_lens = batch["seq_lens"].cuda()
            S = input_ids.size(1)
            block_mask = build_block_mask(traj_lens, seq_lens, S)

            per_token_loss = _forward_per_token_nll(model, input_ids, block_mask, labels, lm_weight)
            shift_labels = labels[:, 1:].contiguous()
            del block_mask, input_ids

            num_valid = (shift_labels != -100).sum()
            if num_valid == 0:
                continue
            token_mask = (shift_labels != -100).float()
            w = sample_weights.unsqueeze(1)
            weighted_loss = per_token_loss * token_mask * w
            loss = weighted_loss.sum() / (token_mask * w).sum()
            unweighted_loss = (per_token_loss * token_mask).sum() / token_mask.sum()

            (loss / cfg.training.grad_accum_steps).backward()

            if (batch_idx + 1) % cfg.training.grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if is_main_process() and global_step % cfg.logging.log_every == 0:
                    cur_lr = scheduler.get_last_lr()[0]
                    if not cfg.logging.get("disable_print_log", False):
                        log.info(f"epoch={epoch} step={global_step}/{total_steps} "
                                 f"loss={loss.item():.4f} lr={cur_lr:.2e} "
                                 f"loss_tokens={int((shift_labels != -100).sum().item())}")
                    if use_wandb:
                        wandb.log({
                            "train/loss": loss.item(),
                            "train/loss_unweighted": unweighted_loss.item(),
                            "train/lr": cur_lr,
                            "train/loss_tokens": int((shift_labels != -100).sum().item()),
                            "train/input_tokens": S,
                            "train/epoch": epoch,
                        }, step=global_step)

                if is_main_process() and (cfg.logging.save_every > 0) and (global_step % cfg.logging.save_every == 0):
                    raw_model.save_pretrained(str(output_dir / f"step_{global_step}"))
                    log.info(f"Saved checkpoint to {output_dir / f'step_{global_step}'}")

                eval_every = cfg.logging.get("eval_every", 0)
                if eval_every and val_dataloaders and global_step % eval_every == 0:
                    for vi, vdl in enumerate(val_dataloaders):
                        vl, vt = validate(model, vdl, lm_weight, prefix=f'Val_{vi}')
                        if is_main_process():
                            log.info(f"[val_{vi}] step={global_step} loss={vl:.4f} tokens={vt}")
                            if use_wandb:
                                wandb.log({f"val/loss_{vi}": vl}, step=global_step)

            del shift_labels, labels, loss, per_token_loss, token_mask, weighted_loss, unweighted_loss
            torch.cuda.empty_cache()

        # per-epoch checkpoint
        if is_main_process():
            raw_model.save_pretrained(str(output_dir / f"epoch_{epoch+1}"))
            log.info(f"Saved epoch checkpoint to {output_dir / f'epoch_{epoch+1}'}")

    for vi, vdl in enumerate(val_dataloaders):
        vl, vt = validate(model, vdl, lm_weight, prefix=f'Val_{vi}')
        if is_main_process():
            log.info(f"[val_{vi}] final loss={vl:.4f} tokens={vt}")
            if use_wandb:
                wandb.log({f"val/loss_{vi}": vl}, step=global_step)

    if is_main_process():
        raw_model.save_pretrained(str(output_dir / "final"))
        log.info(f"Training complete. Final adapter saved to {output_dir / 'final'}")
        if use_wandb:
            wandb.finish()

    if dist.is_initialized():
        dist.destroy_process_group()
    return model


def validate_only(cfg, checkpoint_path: str):
    """Load a trained adapter and report its val loss (no training).

    NOTE: must use flex_attention + compile + the shape warmup, exactly like training —
    running the adapter under SDPA or with dynamic shapes does not reproduce the
    training-time mask and gives a wrong loss.
    """
    from peft import PeftModel

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.model_path)
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.model.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flex_attention",
    )
    model = PeftModel.from_pretrained(base_model, checkpoint_path)
    model.eval().cuda()
    model.forward = torch.compile(model.forward, dynamic=False)

    val_files = list(cfg.data.get("val_files", []) or []) or list(cfg.data.train_files)
    assert val_files, "No val_files or train_files specified in config"
    val_batch_size = cfg.data.get("val_batch_size", cfg.data.batch_size)

    from warmup.adapter_bidi.utils import warmup_lhca_model
    warmup_lhca_model(model, val_batch_size, max_length=cfg.data.max_length)

    val_dataset = LhcaDataset(
        val_files, tokenizer, cfg.data.get("input_type", "o_final"),
        max_length=cfg.data.max_length,
        max_anchor_chars=cfg.data.get("max_anchor_chars", 2000),
        future_start=cfg.data.get("future_start", 0),
    )
    val_dataloader = DataLoader(
        val_dataset, batch_size=val_batch_size, shuffle=False,
        num_workers=cfg.data.num_workers, pin_memory=True,
        collate_fn=LhcaCollator(pad_token_id=tokenizer.pad_token_id),
    )
    print(f"Dataset: {len(val_dataset)} samples from {len(val_files)} files")

    val_loss, val_tokens = validate(model, val_dataloader, _lm_head_weight(model))
    print(f"[VAL RESULT] checkpoint={cfg.model.model_path} adapter={checkpoint_path} "
          f"val_files={val_files[0]} val_loss={val_loss:.4f} val_tokens={val_tokens}")
    return val_loss, val_tokens


if __name__ == "__main__":
    import sys
    from warmup.adapter.utils import load_config_with_base
    config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/train_0.yaml"
    cfg = load_config_with_base(Path(__file__).parent / config_path)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(sys.argv[2:]))

    val_only = cfg.get("val_only", None)
    if val_only:
        if not list(cfg.data.get("val_files", []) or []):
            raise ValueError("val_only requires val_files to be set")
        validate_only(cfg, val_only)
    else:
        if is_main_process():
            print(OmegaConf.to_yaml(cfg))
        train(cfg)
