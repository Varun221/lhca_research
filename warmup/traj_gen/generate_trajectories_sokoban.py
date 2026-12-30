"""
Trajectory generation for the Sokoban environment (text mode).

vLLM data-parallel rollouts with the multi-turn TrajectoryCollector; config.env carries
the sokoban block (dim_room / num_boxes / search_depth / mode).

Boards are procedurally generated per seed, so each round uses a different seed to
get distinct boards.
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import ray
import torch
from functools import partial
from omegaconf import OmegaConf

from verl import DataProto
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.utils import hf_tokenizer
from verl.utils.fs import copy_to_local
from verl.utils.model import compute_position_id_with_mask
from verl.workers.fsdp_workers import ActorRolloutRefWorker

from agent_system.environments.env_package.sokoban import build_sokoban_envs, sokoban_projection
from agent_system.environments.env_manager import SokobanEnvironmentManager
from agent_system.multi_turn_rollout import TrajectoryCollector


def parse_args():
    parser = argparse.ArgumentParser(description="Generate Sokoban trajectories")
    parser.add_argument("--model_path", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--train_data_size", type=int, default=32)
    parser.add_argument("--val_data_size", type=int, default=64)
    parser.add_argument("--max_steps", type=int, default=15)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--n_gpus", type=int, default=8)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.6)
    parser.add_argument("--max_prompt_length", type=int, default=2048)
    parser.add_argument("--max_response_length", type=int, default=512)
    parser.add_argument("--num_cpus_per_env_worker", type=float, default=0.1)
    parser.add_argument("--history_length", type=int, default=2,
                        help="Match GRPO training (env.history_length default=2 -> SOKOBAN_TEMPLATE with history).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ray_dashboard_port", type=int, default=8265)
    parser.add_argument("--ray_temp_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_rounds", type=int, default=1,
                        help="Number of rounds (total train rollouts = train_data_size * group_size * num_rounds)")
    parser.add_argument("--group_size", type=int, default=1,
                        help="Number of rollouts per unique board (total = train_data_size * group_size * num_rounds)")
    # Sokoban board knobs
    parser.add_argument("--dim_room", type=str, default="6,6",
                        help="Room dims as 'H,W' (default 6,6).")
    parser.add_argument("--num_boxes", type=int, default=1)
    parser.add_argument("--search_depth", type=int, default=30)
    parser.add_argument("--sokoban_mode", type=str, default="tiny_rgb_array",
                        help="tiny_rgb_array = text/ASCII (non-VL). rgb_array = image (VL).")
    parser.add_argument("--prompt_template", type=str, default=None,
                        help="Prompt template variant. If not set, uses default template.")
    parser.add_argument("--enable_thinking", type=str, default=None,
                        help="Set enable_thinking for chat template (True/False). If not set, uses model default.")
    return parser.parse_args()


def str_to_bool(s):
    return s.lower() in ("true", "1", "yes")


def build_config(args):
    """Build an OmegaConf config mimicking the ppo_trainer config structure (Sokoban)."""
    dim_room = [int(x) for x in args.dim_room.split(",")]

    config = OmegaConf.create({
        "data": {
            "train_files": os.path.expanduser("~/data/verl-agent/text/train.parquet"),
            "val_files": os.path.expanduser("~/data/verl-agent/text/test.parquet"),
            "train_batch_size": args.train_data_size,
            "val_batch_size": args.val_data_size,
            "max_prompt_length": args.max_prompt_length,
            "max_response_length": args.max_response_length,
            "truncation": "error",
            "return_raw_chat": True,
            "filter_overlong_prompts": True,
            "prompt_key": "prompt",
            "reward_fn_key": "data_source",
            "image_key": "images",
            "trust_remote_code": False,
            "apply_chat_template_kwargs": {"enable_thinking": str_to_bool(args.enable_thinking)} if args.enable_thinking is not None else {},
        },
        "actor_rollout_ref": {
            "hybrid_engine": True,
            "model": {
                "path": args.model_path,
                "use_remove_padding": True,
                "enable_gradient_checkpointing": False,
                "external_lib": None,
                "override_config": {},
                "use_shm": False,
                "lora_rank": 0,
                "trust_remote_code": False,
            },
            "actor": {
                "strategy": "fsdp",
                "ulysses_sequence_parallel_size": 1,
                "fsdp_config": {
                    "fsdp_size": -1,
                    "param_offload": False,
                    "optimizer_offload": False,
                },
                "ppo_mini_batch_size": 64,
                "ppo_micro_batch_size": None,
                "ppo_micro_batch_size_per_gpu": None,
                "use_dynamic_bsz": False,
                "ppo_max_token_len_per_gpu": 16384,
            },
            "ref": {
                "fsdp_config": {"param_offload": False},
                "log_prob_micro_batch_size": None,
                "log_prob_micro_batch_size_per_gpu": None,
            },
            "rollout": {
                "name": "vllm",
                "mode": "sync",
                "temperature": args.temperature,
                "top_k": -1,
                "top_p": 1.0,
                "prompt_length": args.max_prompt_length,
                "response_length": args.max_response_length,
                "dtype": "bfloat16",
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "ignore_eos": False,
                "enforce_eager": False,
                "free_cache_engine": False,
                "load_format": "auto",
                "tensor_model_parallel_size": 1,
                "max_num_batched_tokens": 8192,
                "max_model_len": None,
                "max_num_seqs": 1024,
                "log_prob_micro_batch_size": None,
                "log_prob_micro_batch_size_per_gpu": 16,
                "log_prob_use_dynamic_bsz": False,
                "log_prob_max_token_len_per_gpu": 16384,
                "disable_log_stats": True,
                "enable_chunked_prefill": False,
                "do_sample": True,
                "n": 1,
                "val_kwargs": {
                    "temperature": 0.4,
                    "top_k": -1,
                    "top_p": 1.0,
                    "n": 1,
                    "do_sample": True,
                },
            },
        },
        "env": {
            "env_name": "Sokoban",
            "seed": args.seed,
            "max_steps": args.max_steps,
            "history_length": args.history_length,
            **({"prompt_template": args.prompt_template} if args.prompt_template else {}),
            "resources_per_worker": {
                "num_cpus": args.num_cpus_per_env_worker,
                "num_gpus": 0,
            },
            "rollout": {"n": args.group_size},
            "sokoban": {
                "dim_room": dim_room,
                "num_boxes": args.num_boxes,
                "search_depth": args.search_depth,
                "mode": args.sokoban_mode,
            },
        },
        "trainer": {
            "n_gpus_per_node": args.n_gpus,
            "nnodes": 1,
        },
        "algorithm": {
            "filter_groups": {"enable": False},
        },
    })
    return config


def build_dummy_gen_batch(tokenizer, batch_size):
    """Build a minimal DataProto batch that the TrajectoryCollector expects."""
    dummy_prompt = [{"role": "user", "content": ""}]
    prompt_text = tokenizer.apply_chat_template(
        dummy_prompt, add_generation_prompt=True, tokenize=False
    )
    input_ids = tokenizer.encode(prompt_text, return_tensors="pt", padding=True)
    attention_mask = torch.ones_like(input_ids)
    position_ids = compute_position_id_with_mask(attention_mask)

    input_ids = input_ids.repeat(batch_size, 1)
    attention_mask = attention_mask.repeat(batch_size, 1)
    position_ids = position_ids.repeat(batch_size, 1)

    batch_dict = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
    }

    non_tensor = {
        "raw_prompt": np.array([dummy_prompt] * batch_size, dtype=object),
        "data_source": np.array(["text"] * batch_size, dtype=object),
    }

    data = DataProto.from_dict(batch_dict)
    data.non_tensor_batch = non_tensor
    data.meta_info = {
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "recompute_log_prob": False,
        "do_sample": True,
        "validate": False,
    }
    return data


def _to_jsonable(val):
    """Convert a step field to a parquet/JSON-friendly Python value."""
    if isinstance(val, torch.Tensor):
        val = val.detach().cpu().numpy()
    if isinstance(val, np.generic):
        return val.item()
    if isinstance(val, np.ndarray):
        return val.item() if val.ndim == 0 else val.tolist()
    return val


def trajectories_to_dataframe(total_batch_list, episode_rewards, episode_lengths, success, tokenizer):
    """Convert raw trajectory data into a pandas DataFrame."""
    records = []
    for i in range(len(total_batch_list)):
        traj_steps = []
        traj_uid = None
        for step_data in total_batch_list[i]:
            if not step_data["active_masks"]:
                continue
            traj_uid = step_data.get("traj_uid", traj_uid)

            response_ids = step_data["responses"]
            if isinstance(response_ids, torch.Tensor):
                response_ids = response_ids.cpu()
            response_text = tokenizer.decode(response_ids, skip_special_tokens=False)

            prompt_ids = step_data.get("prompts", None)
            if prompt_ids is not None:
                if isinstance(prompt_ids, torch.Tensor):
                    prompt_ids = prompt_ids.cpu()
                prompt_text = tokenizer.decode(prompt_ids, skip_special_tokens=False)
            else:
                prompt_text = ""

            traj_steps.append({
                "prompt": prompt_text,
                "response": response_text,
                "anchor_obs": _to_jsonable(step_data.get("anchor_obs")),
                "reward": float(step_data["rewards"]),
                "is_action_valid": bool(step_data['is_action_valid'])
            })

        records.append({
            "trajectory_idx": i,
            "traj_uid": _to_jsonable(traj_uid),
            "episode_reward": float(episode_rewards[i]),
            "episode_length": int(episode_lengths[i]),
            "success": bool(success["success_rate"][i]) if "success_rate" in success else False,
            "steps": traj_steps,
        })

    return pd.DataFrame(records)


@ray.remote(num_cpus=1)
class TrajGenRunner:
    def run(self, config, output_dir, num_rounds=1):
        from pprint import pprint
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        local_path = copy_to_local(config.actor_rollout_ref.model.path)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=False)

        # Set up rollout worker group (inference only)
        ray_cls_with_init = RayClassWithInitArgs(
            cls=ray.remote(ActorRolloutRefWorker),
            config=config.actor_rollout_ref,
            role="rollout",
        )
        resource_pool = RayResourcePool(
            process_on_nodes=[config.trainer.n_gpus_per_node] * config.trainer.nnodes
        )
        wg = RayWorkerGroup(
            resource_pool=resource_pool,
            ray_cls_with_init=ray_cls_with_init,
            device_name="cuda",
        )
        wg.init_model()

        # Environment kwargs (match env_manager.py SokobanEnvironmentManager path)
        env_kwargs = {
            "dim_room": OmegaConf.to_container(config.env.sokoban.dim_room, resolve=True),
            "num_boxes": config.env.sokoban.num_boxes,
            "max_steps": config.env.max_steps,
            "search_depth": config.env.sokoban.search_depth,
        }
        sokoban_mode = config.env.sokoban.mode
        resources_per_worker = OmegaConf.to_container(config.env.resources_per_worker, resolve=True)
        projection_f = partial(sokoban_projection)
        traj_collector = TrajectoryCollector(config=config, tokenizer=tokenizer)

        os.makedirs(output_dir, exist_ok=True)
        base_seed = config.env.seed
        batch_size = config.data.train_batch_size

        group_size = config.env.rollout.n
        total_per_round = batch_size * group_size
        print(f"\n{'='*60}")
        print(f"=== {num_rounds} rounds x {batch_size} boards x {group_size} rollouts/board = {num_rounds * total_per_round} total train rollouts ===")
        print(f"{'='*60}\n")

        # --- Train: loop over rounds, accumulate DataFrames ---
        train_dfs = []
        for round_idx in range(num_rounds):
            round_seed = base_seed + round_idx * 1000
            print(f"\n=== Train round {round_idx}/{num_rounds}, seed={round_seed} ===")

            train_envs_raw = build_sokoban_envs(
                seed=round_seed,
                env_num=batch_size,
                group_n=group_size,
                mode=sokoban_mode,
                is_train=True,
                env_kwargs=env_kwargs,
                resources_per_worker=resources_per_worker,
            )
            train_envs = SokobanEnvironmentManager(train_envs_raw, projection_f, config)
            time.sleep(total_per_round * 0.1)

            train_gen_batch = build_dummy_gen_batch(tokenizer, total_per_round)
            train_gen_batch.meta_info["do_sample"] = True
            train_gen_batch.meta_info["global_steps"] = round_idx

            batch_list, rewards, lengths, success, _, _ = \
                traj_collector.vanilla_multi_turn_loop(
                    gen_batch=train_gen_batch,
                    actor_rollout_wg=wg,
                    envs=train_envs,
                )

            df = trajectories_to_dataframe(batch_list, rewards, lengths, success, tokenizer)
            df['trajectory_idx'] = df['trajectory_idx'] + round_idx * total_per_round
            df['group_idx'] = df.index // group_size
            df['group_idx'] = df['group_idx'] + round_idx * batch_size
            df['round'] = round_idx
            train_dfs.append(df)
            train_envs.close()

            sr = success.get('success_rate', np.array([])).mean()
            print(f"  Round {round_idx}: {len(df)} trajectories, success_rate={sr:.3f}")

        # Aggregate and save train
        train_df = pd.concat(train_dfs, ignore_index=True)
        train_path = os.path.join(output_dir, "train_rollouts.parquet")
        train_df.to_parquet(train_path)
        print(f"\n  Train total: {len(train_df)} trajectories, "
              f"success_rate={train_df['success'].mean():.3f}")
        print(f"  Saved to: {train_path}")

        # --- Val: single run ---
        val_seed = base_seed + num_rounds * 1000
        print(f"\n=== Generating val trajectories (n={config.data.val_batch_size}, seed={val_seed}) ===")
        val_envs_raw = build_sokoban_envs(
            seed=val_seed,
            env_num=config.data.val_batch_size,
            group_n=1,
            mode=sokoban_mode,
            is_train=False,
            env_kwargs=env_kwargs,
            resources_per_worker=resources_per_worker,
        )
        val_envs = SokobanEnvironmentManager(val_envs_raw, projection_f, config)
        time.sleep(config.data.val_batch_size * 0.1)

        val_gen_batch = build_dummy_gen_batch(tokenizer, config.data.val_batch_size)
        val_gen_batch.meta_info["do_sample"] = True
        val_gen_batch.meta_info["validate"] = True

        val_batch_list, val_rewards, val_lengths, val_success, _, _ = \
            traj_collector.vanilla_multi_turn_loop(
                gen_batch=val_gen_batch,
                actor_rollout_wg=wg,
                envs=val_envs,
            )

        val_df = trajectories_to_dataframe(
            val_batch_list, val_rewards, val_lengths, val_success, tokenizer
        )
        val_envs.close()

        val_path = os.path.join(output_dir, "val_rollouts.parquet")
        val_df.to_parquet(val_path)
        print(f"  Val: {len(val_df)} trajectories, "
              f"success_rate={val_success.get('success_rate', np.array([])).mean():.3f}")
        print(f"  Saved to: {val_path}")

        print(f"\n{'='*60}")
        print(f"Trajectory generation complete!")
        print(f"  Output: {output_dir}")
        print(f"  Train: {len(train_df)} | Val: {len(val_df)}")
        print(f"{'='*60}\n")

        return {"train_path": train_path, "val_path": val_path}


def main():
    args = parse_args()
    config = build_config(args)

    if not ray.is_initialized():
        ray.init(
            runtime_env={
                "env_vars": {
                    "TOKENIZERS_PARALLELISM": "true",
                    "NCCL_DEBUG": "WARN",
                }
            },
            dashboard_port=args.ray_dashboard_port,
            _temp_dir=args.ray_temp_dir,
        )

    runner = TrajGenRunner.remote()
    result = ray.get(runner.run.remote(config, args.output_dir, args.num_rounds))
    print(f"Done. Output files: {result}")


if __name__ == "__main__":
    main()
