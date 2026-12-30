# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
The main entry point to run the PPO algorithm
"""

import logging
import os
import warnings
from typing import Union

import psutil
import torch
import torch.distributed
from codetiming import Timer
from omegaconf import DictConfig, open_dict
from torch.distributed.device_mesh import init_device_mesh

import verl.utils.torch_functional as verl_F
from verl.utils.py_functional import convert_to_regular_types
from verl import DataProto
from verl.models.transformers.monkey_patch import apply_monkey_patch
from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import Dispatch, register
from verl.utils import hf_processor, hf_tokenizer
from verl.utils.activation_offload import enable_activation_offloading
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.utils.debug import log_gpu_memory_usage
from verl.utils.flops_counter import FlopsCounter
from verl.utils.fs import copy_to_local
from verl.utils.fsdp_utils import (
    CPUOffloadPolicy,
    MixedPrecisionPolicy,
    apply_fsdp2,
    fsdp2_load_full_state_dict,
    fsdp_version,
    get_fsdp_wrap_policy,
    get_init_weight_context_manager,
    init_fn,
    load_fsdp_model_to_gpu,
    load_fsdp_optimizer,
    offload_fsdp_model_to_cpu,
    offload_fsdp_optimizer,
    layered_summon_lora_params,
)
from verl.utils.import_utils import import_external_libs
from verl.utils.model import compute_position_id_with_mask
from verl.workers.sharding_manager.fsdp_ulysses import FSDPUlyssesShardingManager
from verl.utils.device import get_device_name, get_torch_device, is_cuda_available, is_npu_available


from peft import LoraConfig, TaskType, get_peft_model
from codetiming import Timer

import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from peft import PeftModel
from safetensors.torch import save_file
from dataclasses import asdict
import json


logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

device_name = get_device_name()


def create_device_mesh(world_size, fsdp_size):
    if fsdp_size < 0 or fsdp_size >= world_size:
        device_mesh = init_device_mesh(device_name, mesh_shape=(world_size,), mesh_dim_names=["fsdp"])
    else:
        device_mesh = init_device_mesh(device_name, mesh_shape=(world_size // fsdp_size, fsdp_size), mesh_dim_names=["ddp", "fsdp"])
    return device_mesh


def get_sharding_strategy(device_mesh):
    from torch.distributed.fsdp import ShardingStrategy

    if device_mesh.ndim == 1:
        sharding_strategy = ShardingStrategy.FULL_SHARD
    elif device_mesh.ndim == 2:
        sharding_strategy = ShardingStrategy.HYBRID_SHARD
    else:
        raise NotImplementedError(f"Get device mesh ndim={device_mesh.ndim}, but only support 1 or 2")
    return sharding_strategy


class ActorRolloutRefWorker(Worker):
    """
    This worker can be instantiated as a standalone actor or a standalone rollout or a standalone reference policy
    or a hybrid engine based on the config.rollout
    """

    def __init__(self, config: DictConfig, role: str):
        super().__init__()
        self.config = config
        import random

        import numpy as np
        import torch.distributed

        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)

        if not torch.distributed.is_initialized():
            rank = int(os.environ.get("RANK", 0))
            world_size = int(os.environ.get("WORLD_SIZE", 1))
            torch.distributed.init_process_group(backend="cpu:gloo,cuda:nccl" if is_cuda_available else "cpu:gloo,npu:hccl", rank=rank, world_size=world_size)

        # build device mesh for FSDP
        world_size = torch.distributed.get_world_size()
        # TODO(sgm): support FSDP hybrid shard for larger model
        self.device_mesh = create_device_mesh(world_size=world_size, fsdp_size=self.config.actor.fsdp_config.fsdp_size)

        # build device mesh for Ulysses Sequence Parallel
        self.ulysses_device_mesh = None
        self.ulysses_sequence_parallel_size = self.config.actor.get("ulysses_sequence_parallel_size", 1)
        dp = world_size // self.ulysses_sequence_parallel_size
        if self.ulysses_sequence_parallel_size > 1:
            self.ulysses_device_mesh = init_device_mesh(device_name, mesh_shape=(dp, self.ulysses_sequence_parallel_size), mesh_dim_names=["dp", "sp"])

        self.ulysses_sharding_manager = FSDPUlyssesShardingManager(self.ulysses_device_mesh)

        # Credit adapter gates. When lhca_enable OR istar_enable, LoRA lives ONLY in the
        # separate credit adapter, so the actor is forced to full-parameter (no LoRA).
        self._lhca_enable = self.config.model.get('lhca_enable', False)
        self._istar_enable = self.config.model.get('istar_enable', False)
        if self._lhca_enable:
            self._lhca_input_type = self.config.model.get('lhca_input_type', 'o_final')
            # LHCA-BIDI layout: [prompt_t | response_t | future] under a block attention mask.
            self._lhca_bidi = self.config.model.get('lhca_bidi', False)
            from warmup.inputs import INPUT_TYPES
            assert self._lhca_input_type in INPUT_TYPES, \
                f"lhca_input_type must be one of {INPUT_TYPES}, got {self._lhca_input_type!r}"
            self._lora_rank = 0
            self._is_lora = False
        elif self._istar_enable:
            # iStar implicit PRM: a separate full-parameter model scoring plain
            # [prompt|response] steps; actor LoRA suppressed exactly as in the lhca path.
            self._lora_rank = 0
            self._is_lora = False
        else:
            self._lora_rank = self.config.model.get('lora_rank', 0)
            self._is_lora = self._lora_rank > 0

        self.role = role
        assert self.role in ["actor", "rollout", "ref", "actor_rollout", "actor_rollout_ref"]

        self._is_actor = self.role in ["actor", "actor_rollout", "actor_rollout_ref"]
        self._is_rollout = self.role in ["rollout", "actor_rollout", "actor_rollout_ref"]
        self._is_ref = self.role in ["ref", "actor_rollout_ref"]

        self._is_offload_param = False
        self._is_offload_optimizer = False
        if self._is_actor:
            self._is_offload_param = self.config.actor.fsdp_config.get("param_offload", False)
            self._is_offload_optimizer = self.config.actor.fsdp_config.get("optimizer_offload", False)
        elif self._is_ref:
            # TODO: it seems that manual offload is slowly than FSDP offload
            self._is_offload_param = self.config.ref.fsdp_config.get("param_offload", False)

        # normalize config
        if self._is_actor:
            self.config.actor.ppo_mini_batch_size *= self.config.rollout.n
            self.config.actor.ppo_mini_batch_size //= self.device_mesh.size() // self.ulysses_sequence_parallel_size
            assert self.config.actor.ppo_mini_batch_size > 0, f"ppo_mini_batch_size {self.config.actor.ppo_mini_batch_size} should be larger than 0 after normalization"
            # micro bsz
            if self.config.actor.ppo_micro_batch_size is not None:
                self.config.actor.ppo_micro_batch_size //= self.device_mesh.size() // self.ulysses_sequence_parallel_size
                self.config.actor.ppo_micro_batch_size_per_gpu = self.config.actor.ppo_micro_batch_size

            if self.config.actor.ppo_micro_batch_size_per_gpu is not None:
                assert self.config.actor.ppo_mini_batch_size % self.config.actor.ppo_micro_batch_size_per_gpu == 0, f"normalized ppo_mini_batch_size {self.config.actor.ppo_mini_batch_size} should be divisible by ppo_micro_batch_size_per_gpu {self.config.actor.ppo_micro_batch_size_per_gpu}"
                assert self.config.actor.ppo_mini_batch_size // self.config.actor.ppo_micro_batch_size_per_gpu > 0, f"normalized ppo_mini_batch_size {self.config.actor.ppo_mini_batch_size} should be larger than ppo_micro_batch_size_per_gpu {self.config.actor.ppo_micro_batch_size_per_gpu}"

        # normalize rollout config
        if self._is_rollout and self.config.rollout.log_prob_micro_batch_size is not None:
            self.config.rollout.log_prob_micro_batch_size //= self.device_mesh.size() // self.ulysses_sequence_parallel_size
            self.config.rollout.log_prob_micro_batch_size_per_gpu = self.config.rollout.log_prob_micro_batch_size
        # normalize ref config
        if self._is_ref and self.config.ref.log_prob_micro_batch_size is not None:
            self.config.ref.log_prob_micro_batch_size //= self.device_mesh.size() // self.ulysses_sequence_parallel_size
            self.config.ref.log_prob_micro_batch_size_per_gpu = self.config.ref.log_prob_micro_batch_size

    def _build_model_optimizer(
        self,
        model_path,
        fsdp_config,
        optim_config,
        override_model_config,
        use_remove_padding=False,
        use_fused_kernels=False,
        enable_gradient_checkpointing=False,
        trust_remote_code=False,
        use_liger=False,
        role="actor",
        enable_activation_offload=False,
    ):
        from torch import optim
        from torch.distributed.fsdp import CPUOffload, MixedPrecision
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForVision2Seq

        from verl.utils.model import get_generation_config, print_model_size, update_model_config
        from verl.utils.torch_dtypes import PrecisionType

        assert role in ["actor", "ref"]

        log_gpu_memory_usage(f"Before init {role} from HF AutoModel", logger=logger)
        local_path = model_path

        # note that we have to create model in fp32. Otherwise, the optimizer is in bf16, which is incorrect
        # TODO(zhangchi.usc1992): 1. support create from random initialized model. 2. Support init with FSDP directly
        self.tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        self.processor = hf_processor(local_path, trust_remote_code=trust_remote_code)

        torch_dtype = fsdp_config.get("model_dtype", None)
        if torch_dtype is None:
            torch_dtype = torch.float32 if self._is_actor else torch.bfloat16
        else:
            torch_dtype = PrecisionType.to_dtype(torch_dtype)

        # override model kwargs
        actor_model_config = AutoConfig.from_pretrained(local_path, trust_remote_code=trust_remote_code, attn_implementation="flash_attention_2")
                
        # patch for kimi-vl
        if getattr(actor_model_config, "model_type", None) == "kimi_vl":
            actor_model_config.text_config.topk_method = "greedy"

        self.generation_config = get_generation_config(local_path, trust_remote_code=trust_remote_code)

        override_config_kwargs = {
            "bos_token_id": self.tokenizer.bos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        override_config_kwargs.update(override_model_config)
        update_model_config(actor_model_config, override_config_kwargs=override_config_kwargs)
        if self.rank == 0:
            print(f"Model config after override: {actor_model_config}")

        # NOTE(fix me): tie_word_embedding causes meta_tensor init to hang
        init_context = get_init_weight_context_manager(use_meta_tensor=not actor_model_config.tie_word_embeddings, mesh=self.device_mesh)

        with init_context(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if type(actor_model_config) in AutoModelForVision2Seq._model_mapping.keys():
                actor_module_class = AutoModelForVision2Seq
            else:
                actor_module_class = AutoModelForCausalLM

            actor_module = actor_module_class.from_pretrained(
                pretrained_model_name_or_path=local_path,
                torch_dtype=torch_dtype,
                config=actor_model_config,
                trust_remote_code=trust_remote_code,
            )

            # Apply Liger kernel to the model if use_liger is set to True
            if use_liger:
                from liger_kernel.transformers.monkey_patch import _apply_liger_kernel_to_instance

                _apply_liger_kernel_to_instance(model=actor_module)

            fused_kernel_options = self.config.model.get("fused_kernel_options", None)
            fused_kernels_backend = "torch"
            fused_kernels_backend = (
                fused_kernel_options.get("impl_backend", None) if fused_kernel_options is not None else None
            )

            apply_monkey_patch(
                model=actor_module,
                use_remove_padding=use_remove_padding,
                ulysses_sp_size=self.ulysses_sequence_parallel_size,
                use_fused_kernels=use_fused_kernels,
                fused_kernels_backend=fused_kernels_backend,
            )

            # some parameters may not in torch_dtype. TODO(zhangchi.usc1992) remove this after we switch to fsdp2
            actor_module.to(torch_dtype)

            if enable_gradient_checkpointing:
                actor_module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if self._is_lora:
                print("Applying LoRA to actor module")
                actor_module.enable_input_require_grads()
                # Convert config to regular Python types before creating PEFT model
                lora_config = {
                    'task_type': TaskType.CAUSAL_LM,
                    'r': self.config.model.lora_rank,
                    'lora_alpha': self.config.model.lora_alpha,
                    'target_modules': convert_to_regular_types(self.config.model.target_modules),
                    'bias': "none"
                }
                actor_module = get_peft_model(actor_module, LoraConfig(**lora_config))
        torch.distributed.barrier()

        if self.rank == 0:
            print_model_size(actor_module)

        log_gpu_memory_usage(f"After init {role} from HF AutoModel", logger=logger)

        # We wrap FSDP for rollout as well
        mixed_precision_config = fsdp_config.get("mixed_precision", None)
        if mixed_precision_config is not None:
            param_dtype = PrecisionType.to_dtype(mixed_precision_config.get("param_dtype", "bf16"))
            reduce_dtype = PrecisionType.to_dtype(mixed_precision_config.get("reduce_dtype", "fp32"))
            buffer_dtype = PrecisionType.to_dtype(mixed_precision_config.get("buffer_dtype", "fp32"))
        else:
            param_dtype = torch.bfloat16
            reduce_dtype = torch.float32
            buffer_dtype = torch.float32

        mixed_precision = MixedPrecision(param_dtype=param_dtype, reduce_dtype=reduce_dtype, buffer_dtype=buffer_dtype)

        auto_wrap_policy = get_fsdp_wrap_policy(module=actor_module, config=fsdp_config.get("wrap_policy", None), is_lora=self.config.model.get('lora_rank', 0) > 0)

        if self._is_rollout and self.config.rollout.name == "hf":
            # TODO(zhangchi.usc1992, shengguangming) fix me. Current, auto_wrap_policy causes HFRollout to hang in Gemma
            auto_wrap_policy = None

        print(f"wrap_policy: {auto_wrap_policy}")

        fsdp_mesh = self.device_mesh
        sharding_strategy = get_sharding_strategy(fsdp_mesh)

        # TODO: add transformer policy
        # We force reference policy to use CPUOffload to save memory.
        # We force turn off CPUOffload for actor because it causes incorrect results when using grad accumulation
        cpu_offload = None if role == "actor" else CPUOffload(offload_params=True)
        fsdp_strategy = self.config.actor.strategy
        if fsdp_strategy == "fsdp":
            actor_module_fsdp = FSDP(
                actor_module,
                cpu_offload=cpu_offload,
                param_init_fn=init_fn,
                use_orig_params=False,
                auto_wrap_policy=auto_wrap_policy,
                device_id=get_torch_device().current_device(),
                sharding_strategy=sharding_strategy,  # zero3
                mixed_precision=mixed_precision,
                sync_module_states=True,
                device_mesh=self.device_mesh,
                forward_prefetch=False,
            )
        elif fsdp_strategy == "fsdp2":
            assert CPUOffloadPolicy is not None, "PyTorch version >= 2.4 is required for using fully_shard API (FSDP2)"
            mp_policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce_dtype, cast_forward_inputs=True)
            if role == "actor" and fsdp_config.offload_policy:
                cpu_offload = CPUOffloadPolicy(pin_memory=True)
                self._is_offload_param = False
                self._is_offload_optimizer = False
            else:
                cpu_offload = None if role == "actor" else CPUOffloadPolicy(pin_memory=True)

            fsdp_kwargs = {
                "mesh": fsdp_mesh,
                "mp_policy": mp_policy,
                "offload_policy": cpu_offload,
                "reshard_after_forward": fsdp_config.reshard_after_forward,
            }
            full_state = actor_module.state_dict()
            apply_fsdp2(actor_module, fsdp_kwargs, fsdp_config)
            fsdp2_load_full_state_dict(actor_module, full_state, fsdp_mesh, cpu_offload)
            actor_module_fsdp = actor_module
        else:
            raise NotImplementedError(f"not implement {fsdp_strategy}")

        if enable_activation_offload:
            enable_activation_offloading(actor_module_fsdp, fsdp_strategy, enable_gradient_checkpointing)

        log_gpu_memory_usage(f"After {role} FSDP init", logger=logger)

        # TODO: add more optimizer args into config
        if role == "actor" and optim_config is not None:
            from verl.utils.torch_functional import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup

            actor_optimizer = optim.AdamW(
                actor_module_fsdp.parameters(),
                lr=optim_config.lr,
                betas=optim_config.get("betas", (0.9, 0.999)),
                weight_decay=optim_config.get("weight_decay", 1e-2),
            )

            total_steps = optim_config.get("total_training_steps", 0)
            num_warmup_steps = int(optim_config.get("lr_warmup_steps", -1))
            warmup_style = optim_config.get("warmup_style", "constant")
            min_lr_ratio = optim_config.get("min_lr_ratio", 0.0)
            num_cycles = optim_config.get("num_cycles", 0.5)
            if num_warmup_steps < 0:
                num_warmup_steps_ratio = optim_config.get("lr_warmup_steps_ratio", 0.0)
                num_warmup_steps = int(num_warmup_steps_ratio * total_steps)

            print(f"Total steps: {total_steps}, num_warmup_steps: {num_warmup_steps}")

            if warmup_style == "constant":
                actor_lr_scheduler = get_constant_schedule_with_warmup(optimizer=actor_optimizer, num_warmup_steps=num_warmup_steps)
            elif warmup_style == "cosine":
                actor_lr_scheduler = get_cosine_schedule_with_warmup(optimizer=actor_optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=total_steps, min_lr_ratio=min_lr_ratio, num_cycles=num_cycles)
            else:
                raise NotImplementedError(f"Warmup style {warmup_style} is not supported")

            log_gpu_memory_usage(f"After {role} optimizer init", logger=logger)
        else:
            actor_optimizer = None
            actor_lr_scheduler = None

        return actor_module_fsdp, actor_optimizer, actor_lr_scheduler, actor_model_config

    def _build_rollout(self, trust_remote_code=False):
        from torch.distributed.device_mesh import init_device_mesh

        # TODO(sgm): support FSDP hybrid shard for larger model
        infer_tp = self.config.rollout.tensor_model_parallel_size
        dp = self.world_size // infer_tp
        assert self.world_size % infer_tp == 0, f"rollout world_size: {self.world_size} is not divisible by infer_tp: {infer_tp}"
        rollout_device_mesh = init_device_mesh(device_name, mesh_shape=(dp, infer_tp), mesh_dim_names=["dp", "infer_tp"])
        rollout_name = self.config.rollout.name
        if rollout_name == "hf":
            from verl.workers.rollout import HFRollout
            from verl.workers.sharding_manager.base import BaseShardingManager

            rollout = HFRollout(module=self.actor_module_fsdp, config=self.config.rollout)
            rollout_sharding_manager = BaseShardingManager()
            # TODO: a sharding manager that do nothing?

        elif rollout_name == "vllm":
            from verl.workers.rollout.vllm_rollout import vllm_mode, vLLMRollout
            from verl.workers.sharding_manager.fsdp_vllm import FSDPVLLMShardingManager

            log_gpu_memory_usage(f"Before building {rollout_name} rollout", logger=logger)
            local_path = copy_to_local(self.config.model.path, use_shm=self.config.model.get('use_shm', False))
            lora_kwargs = {'lora_kwargs': {"enable_lora":True, "max_loras":1, "max_lora_rank":self._lora_rank}} if self._is_lora else {}
            # lora_kwargs = {}
            if vllm_mode == "customized":
                rollout = vLLMRollout(
                    actor_module=self.actor_module_fsdp,
                    config=self.config.rollout,
                    tokenizer=self.tokenizer,
                    model_hf_config=self.actor_model_config,
                    trust_remote_code=trust_remote_code,
                    **lora_kwargs)
            elif vllm_mode == "spmd":
                from verl.workers.rollout.vllm_rollout import vLLMAsyncRollout

                vllm_rollout_cls = vLLMRollout if self.config.rollout.mode == "sync" else vLLMAsyncRollout
                rollout = vllm_rollout_cls(
                    model_path=local_path,
                    config=self.config.rollout,
                    tokenizer=self.tokenizer,
                    model_hf_config=self.actor_model_config,
                    device_mesh=rollout_device_mesh,
                    trust_remote_code=trust_remote_code,
                    **lora_kwargs)
            else:
                raise NotImplementedError("vllm_mode must be 'customized' or 'spmd'")

            log_gpu_memory_usage(f"After building {rollout_name} rollout", logger=logger)
            full_params = torch.distributed.get_world_size() == 1
            rollout_sharding_manager = FSDPVLLMShardingManager(
                module=self.actor_module_fsdp,
                inference_engine=rollout.inference_engine,
                model_config=self.actor_model_config,
                full_params=full_params,
                device_mesh=rollout_device_mesh,
                offload_param=self._is_offload_param,
                load_format=self.config.rollout.load_format,
                layered_summon=self.config.rollout.get('layered_summon', False),
            )
            log_gpu_memory_usage("After building sharding manager", logger=logger)

        elif rollout_name in ["sglang", "sglang_async"]:
            if rollout_name == "sglang_async":
                warnings.warn(
                    "'sglang_async' has been deprecated and merged into 'sglang'. "
                    "Please use 'sglang' going forward.",
                    DeprecationWarning,
                    stacklevel=2,
                )
            from verl.workers.rollout.sglang_rollout import SGLangRollout
            # NOTE(linjunrong): Due to recent fp8 support in SGLang. Now importing any symbol relate to
            # SGLang's model_runner would check CUDA device capability. However, due to verl's setting,
            # the main process of ray can not find any CUDA device, which would potentially lead to:
            # "RuntimeError: No CUDA GPUs are available".
            # For this reason, sharding_manager.__init__ should not import FSDPSGLangShardingManager and
            # we import it here use the abs path.
            # check: https://github.com/sgl-project/sglang/blob/00f42707eaddfc2c0528e5b1e0094025c640b7a0/python/sglang/srt/layers/quantization/fp8_utils.py#L76

            from verl.workers.sharding_manager.fsdp_sglang import FSDPSGLangShardingManager

            local_path = copy_to_local(self.config.model.path)
            log_gpu_memory_usage(f"Before building {rollout_name} rollout", logger=logger)
            rollout = SGLangRollout(
                actor_module=local_path,
                config=self.config.rollout,
                tokenizer=self.tokenizer,
                model_hf_config=self.actor_model_config,
                trust_remote_code=trust_remote_code,
            )
            log_gpu_memory_usage(f"After building {rollout_name} rollout", logger=logger)

            if torch.distributed.get_world_size() == 1:
                self.config.rollout.load_format = "dummy_hf"
            rollout_sharding_manager = FSDPSGLangShardingManager(
                module=self.actor_module_fsdp,
                inference_engine=rollout._engine,
                model_config=self.actor_model_config,
                full_params="hf" in self.config.rollout.load_format,
                device_mesh=rollout_device_mesh,
                offload_param=self._is_offload_param,
            )
            log_gpu_memory_usage("After building sharding manager", logger=logger)

        else:
            raise NotImplementedError(f"Rollout name: {self.config.rollout.name} is not supported")

        return rollout, rollout_sharding_manager

    def _build_lhca_adapter(self, local_path):
        """Build the separate FSDP-wrapped LoRA credit adapter (pi_phi / log h producer).

        Actor LoRA is suppressed (see __init__), so the adapter is the only LoRA module.
        Causal layout with flash_attention_2, or with lhca_bidi the bidi layout with
        flex_attention and a per-sample block mask. The adapter is always refreshed online, so an
        AdamW optimizer is created here. Optional warm-start from lhca_adapter_path, which must
        hold exactly the LoRA tensors this adapter has (same rank and target modules).
        """
        import os
        import types as _types
        from transformers import AutoConfig, AutoModelForCausalLM
        from torch.distributed.fsdp import CPUOffload
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        mcfg = self.config.model
        attn_impl = "flex_attention" if self._lhca_bidi else "flash_attention_2"

        lhca_config = AutoConfig.from_pretrained(
            local_path, trust_remote_code=mcfg.get("trust_remote_code", False),
            attn_implementation=attn_impl,
        )
        # We build a separate actor with LoRA and sync weights at each training step. The most efficient version of this implementation, attaches the adapter to the policy being trained. 
        lhca_model = AutoModelForCausalLM.from_pretrained(
            local_path, torch_dtype=torch.bfloat16, config=lhca_config,
            trust_remote_code=mcfg.get("trust_remote_code", False), device_map="cpu",
        )
        lhca_model.enable_input_require_grads()

        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=mcfg.get('lhca_lora_rank', 32),
            lora_alpha=mcfg.get('lhca_lora_alpha', 64),
            target_modules=convert_to_regular_types(mcfg.get('lhca_target_modules', 'all-linear')),
            bias="none",
        )
        lhca_model = get_peft_model(lhca_model, lora_config)

        # Optional warm-start from an offline-trained adapter dir.
        adapter_path = mcfg.get('lhca_adapter_path', None)
        if adapter_path:
            adapter_file = os.path.join(adapter_path, "adapter_model.safetensors")
            if os.path.exists(adapter_file):
                from safetensors.torch import load_file
                adapter_state = load_file(adapter_file, device="cpu")
            else:
                adapter_state = torch.load(os.path.join(adapter_path, "adapter_model.bin"), map_location="cpu")
            adapter_state = {
                k.replace("lora_A.weight", "lora_A.default.weight").replace("lora_B.weight", "lora_B.default.weight"): v
                for k, v in adapter_state.items()
            }
            lora_keys = {k for k in lhca_model.state_dict() if "lora_" in k}
            missing, unexpected = lora_keys - set(adapter_state), set(adapter_state) - lora_keys
            if missing or unexpected:
                raise ValueError(f"[LHCA] warm-start adapter {adapter_path} does not match the adapter's LoRA "
                                 f"tensors ({len(missing)} missing, {len(unexpected)} unexpected); check "
                                 f"lhca_lora_rank / lhca_target_modules against the offline warmup config.")
            lhca_model.load_state_dict(adapter_state, strict=False)
            if self.rank == 0:
                print(f"[LHCA] warm-start adapter from {adapter_path}: loaded {len(adapter_state)} tensors", flush=True)

        for p in lhca_model.parameters():
            if p.dtype == torch.float32:
                p.data = p.data.to(torch.bfloat16)
        lhca_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        # Fused-logits forward patch (avoid materializing the full (B,S,vocab) logits), with a
        # compiled trunk.
        from verl.utils.experimental.torch_functional import FusedLinearForPPO
        fused = FusedLinearForPPO(chunk_size=512)
        causal_lm = lhca_model.base_model.model

        def _trunk_call(input_ids, attention_mask):
            return causal_lm.model(input_ids=input_ids, attention_mask=attention_mask)[0]

        # The bidi trunk runs uncompiled: flex_attention compiles its own kernels.
        trunk = _trunk_call if self._lhca_bidi else torch.compile(_trunk_call, dynamic=True)

        def _forward_for_ppo(self, input_ids=None, attention_mask=None, labels=None, temperature=1.0, **kw):
            hidden = trunk(input_ids, attention_mask)
            shift_labels = labels[:, 1:].contiguous()
            shift_hidden = hidden[:, :-1, :].contiguous()
            safe_ids = shift_labels.clone()
            safe_ids[safe_ids == -100] = 0
            log_probs, _ = fused(
                hidden_states=shift_hidden, vocab_weights=self.lm_head.weight,
                input_ids=safe_ids, temperature=temperature,
            )
            return (-log_probs).masked_fill(shift_labels == -100, 0.0)

        # We patch the forward call before wrapping with FSDP.
        causal_lm.forward = _types.MethodType(_forward_for_ppo, causal_lm)

        param_offload = mcfg.get('lhca_param_offload', False)
        wrap_policy = get_fsdp_wrap_policy(module=lhca_model, config=None, is_lora=True)
        self.lhca_module_fsdp = FSDP(
            lhca_model,
            cpu_offload=CPUOffload(offload_params=True) if param_offload else None,
            param_init_fn=init_fn, use_orig_params=True,
            auto_wrap_policy=wrap_policy,
            device_id=get_torch_device().current_device(),
            sharding_strategy=get_sharding_strategy(self.device_mesh),
            sync_module_states=False, device_mesh=self.device_mesh, forward_prefetch=False,
        )
        self._lhca_param_names_clean = {
            n.replace("_fsdp_wrapped_module.", ""): n
            for n, _ in self.lhca_module_fsdp.named_parameters()
        }

        self.lhca_optimizer = torch.optim.AdamW(
            [p for p in self.lhca_module_fsdp.parameters() if p.requires_grad],
            lr=mcfg.get('lhca_lr', 2e-5), weight_decay=0.01,
        )

        # Per-token NLL through the outer FSDP module (patched forward above).
        def _forward_loss(input_ids, attention_mask, labels):
            return self.lhca_module_fsdp(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

        self._lhca_forward_loss = _forward_loss

        # Warm up the compiled forward over powers of 2: the fused trunk (dynamic=True) needs a
        # couple of shapes to build its dynamic graph rather than recompiling on each new
        # sequence length online; bidi's flex_attention compiles per static block-mask shape.
        max_length = mcfg.get('lhca_max_length', 4096)
        micro_batch = mcfg.get('lhca_micro_batch_size', 8)
        device = get_torch_device().current_device()
        self.lhca_module_fsdp.train()
        s = 128
        while s <= max_length:
            dummy_ids = torch.zeros(micro_batch, s, dtype=torch.long, device=device)
            dummy_labels = torch.full((micro_batch, s), -100, dtype=torch.long, device=device)
            dummy_labels[:, 10:20] = 0
            if self._lhca_bidi:
                from warmup.inputs_bidi import build_block_mask
                attn = build_block_mask(torch.full((micro_batch,), s // 2, dtype=torch.long, device=device),
                                        torch.full((micro_batch,), s, dtype=torch.long, device=device), s)
            else:
                attn = torch.ones(micro_batch, s, dtype=torch.long, device=device)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                per_token_nll = self._lhca_forward_loss(dummy_ids, attn, dummy_labels)
                (per_token_nll.flatten()[0] * 0).backward()
            self.lhca_optimizer.zero_grad()
            get_torch_device().empty_cache()
            s *= 2
        if self.world_size > 1:
            dist.barrier()

        if param_offload:
            offload_fsdp_model_to_cpu(self.lhca_module_fsdp)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        from verl.workers.actor import DataParallelPPOActor

        # This is used to import external_lib into the huggingface systems
        import_external_libs(self.config.model.get("external_lib", None))

        from omegaconf import OmegaConf

        override_model_config = OmegaConf.to_container(self.config.model.get("override_config", OmegaConf.create()))

        use_remove_padding = self.config.model.get("use_remove_padding", False)
        use_shm = self.config.model.get('use_shm', False)
        use_fused_kernels = self.config.model.get("use_fused_kernels", False)

        if self._is_actor or self._is_rollout:
            # we need the model for actor and rollout
            if self._is_actor:
                optim_config = self.config.actor.optim
                fsdp_config = self.config.actor.fsdp_config
            else:
                optim_config = None
                fsdp_config = OmegaConf.create()

            local_path = copy_to_local(self.config.model.path, use_shm=use_shm)
            (
                self.actor_module_fsdp,
                self.actor_optimizer,
                self.actor_lr_scheduler,
                self.actor_model_config,
            ) = self._build_model_optimizer(
                model_path=local_path,
                fsdp_config=fsdp_config,
                optim_config=optim_config,
                override_model_config=override_model_config,
                use_remove_padding=use_remove_padding,
                use_fused_kernels=use_fused_kernels,
                enable_gradient_checkpointing=self.config.model.get("enable_gradient_checkpointing", False),
                trust_remote_code=self.config.model.get("trust_remote_code", False),
                use_liger=self.config.model.get("use_liger", False),
                role="actor",
                enable_activation_offload=self.config.model.get("enable_activation_offload", False),
            )

            # get the original unwrapped module
            if fsdp_version(self.actor_module_fsdp) == 1:
                self.actor_module = self.actor_module_fsdp._fsdp_wrapped_module

            if self._is_offload_param:
                offload_fsdp_model_to_cpu(self.actor_module_fsdp)
                log_gpu_memory_usage("After offload actor model during init", logger=logger)

            if self._is_offload_optimizer:
                offload_fsdp_optimizer(optimizer=self.actor_optimizer)
                log_gpu_memory_usage("After offload actor optimizer during init", logger=logger)
        # load from checkpoint
        if self._is_actor:
            OmegaConf.set_struct(self.config.actor, True)
            with open_dict(self.config.actor):
                self.config.actor.use_remove_padding = use_remove_padding
                self.config.actor.use_fused_kernels = use_fused_kernels
            self.actor = DataParallelPPOActor(config=self.config.actor, actor_module=self.actor_module_fsdp, actor_optimizer=self.actor_optimizer)

        if self._is_rollout:
            self.rollout, self.rollout_sharding_manager = self._build_rollout(trust_remote_code=self.config.model.get("trust_remote_code", False))

        if self._is_ref:
            local_path = copy_to_local(self.config.model.path, use_shm=use_shm)
            self.ref_module_fsdp = self._build_model_optimizer(
                model_path=local_path,
                fsdp_config=self.config.ref.fsdp_config,
                optim_config=None,
                override_model_config=override_model_config,
                use_remove_padding=use_remove_padding,
                use_fused_kernels=use_fused_kernels,
                trust_remote_code=self.config.model.get("trust_remote_code", False),
                use_liger=self.config.model.get("use_liger", False),
                role="ref",
            )[0]
            OmegaConf.set_struct(self.config.ref, True)
            with open_dict(self.config.ref):
                self.config.ref.use_remove_padding = use_remove_padding
                self.config.ref.use_fused_kernels = use_fused_kernels
            self.ref_policy = DataParallelPPOActor(config=self.config.ref, actor_module=self.ref_module_fsdp)

        if self._is_actor:
            self.flops_counter = FlopsCounter(self.actor_model_config)
            self.checkpoint_manager = FSDPCheckpointManager(
                model=self.actor_module_fsdp,
                optimizer=self.actor.actor_optimizer,
                lr_scheduler=self.actor_lr_scheduler,
                processing_class=self.processor if self.processor is not None else self.tokenizer,
                checkpoint_contents=self.config.actor.checkpoint.contents,
            )

        if self._lhca_enable and self._is_actor:
            lhca_local_path = copy_to_local(self.config.model.path, use_shm=use_shm)
            self._build_lhca_adapter(lhca_local_path)

        if self._istar_enable and self._is_actor:
            istar_local_path = copy_to_local(self.config.model.path, use_shm=use_shm)
            self._build_istar_rm_full(istar_local_path)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_actor(self, data: DataProto):
        # Support all hardwares
        data = data.to(get_torch_device().current_device())

        assert self._is_actor
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)
        if self._is_offload_optimizer:
            load_fsdp_optimizer(optimizer=self.actor_optimizer, device_id=get_torch_device().current_device())

        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data=data)
            # perform training
            with Timer(name="update_policy", logger=None) as timer:
                metrics = self.actor.update_policy(data=data)
            delta_time = timer.last
            global_num_tokens = data.meta_info["global_token_num"]
            estimated_flops, promised_flops = self.flops_counter.estimate_flops(global_num_tokens, delta_time)
            metrics["perf/mfu/actor"] = estimated_flops * self.config.actor.ppo_epochs / promised_flops / self.world_size
            metrics["perf/max_memory_allocated_gb"] = get_torch_device().max_memory_allocated() / (1024**3)
            metrics["perf/max_memory_reserved_gb"] = get_torch_device().max_memory_reserved() / (1024**3)
            metrics["perf/cpu_memory_used_gb"] = psutil.virtual_memory().used / (1024**3)

            lr = self.actor_lr_scheduler.get_last_lr()[0]
            metrics["actor/lr"] = lr
            self.actor_lr_scheduler.step()

            # TODO: here, we should return all metrics
            output = DataProto(meta_info={"metrics": metrics})

            output = self.ulysses_sharding_manager.postprocess_data(data=output)
            output = output.to("cpu")

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
            log_gpu_memory_usage("After offload actor model during update_actor", logger=logger)
        if self._is_offload_optimizer:
            offload_fsdp_optimizer(optimizer=self.actor_optimizer)
            log_gpu_memory_usage("After offload actor optimizer during update_actor", logger=logger)

        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def generate_sequences(self, prompts: DataProto):
        # Support all hardwares
        prompts = prompts.to(get_torch_device().current_device())

        assert self._is_rollout

        meta_info = {
            "eos_token_id": self.generation_config.eos_token_id if self.generation_config is not None else self.tokenizer.eos_token_id,
            "pad_token_id": self.generation_config.pad_token_id if self.generation_config is not None else self.tokenizer.pad_token_id,
        }
        prompts.meta_info.update(meta_info)
        with self.rollout_sharding_manager:
            log_gpu_memory_usage("After entering rollout sharding manager", logger=logger)

            prompts = self.rollout_sharding_manager.preprocess_data(prompts)
            output = self.rollout.generate_sequences(prompts=prompts)
            
            log_gpu_memory_usage("After rollout generation", logger=logger)

            output = self.rollout_sharding_manager.postprocess_data(output)

        output = output.to("cpu")

        # clear kv cache
        get_torch_device().empty_cache()
        return output


    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_log_prob(self, data: DataProto):
        # when is_lora is True, we use the actor without lora applied to calculate the log_prob
        # which is mostly used for ref log_prob calculation
        assert self._is_actor
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)

        # Support all hardwares
        from contextlib import nullcontext
        is_lora = data.meta_info.pop("is_lora", False)
        adapter_ctx = self.actor.actor_module.disable_adapter() if is_lora else nullcontext()
        data = data.to(get_torch_device().current_device())
        # we should always recompute old_log_probs when it is HybridEngine
        data.meta_info["micro_batch_size"] = self.config.rollout.log_prob_micro_batch_size_per_gpu
        data.meta_info["max_token_len"] = self.config.rollout.log_prob_max_token_len_per_gpu
        data.meta_info["use_dynamic_bsz"] = self.config.rollout.log_prob_use_dynamic_bsz
        data.meta_info["temperature"] = self.config.rollout.temperature
        # perform recompute log_prob
        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data)
            with adapter_ctx:
                output, entropys = self.actor.compute_log_prob(data=data, calculate_entropy=True)
            output = DataProto.from_dict(
                tensors={"old_log_probs": output, "entropys": entropys},
                meta_info={"temperature": self.config.rollout.temperature},
            )
            output = self.ulysses_sharding_manager.postprocess_data(output)

        output = output.to("cpu")

        # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
        # unshard the root FSDP module
        if self.world_size > 1 and fsdp_version(self.actor.actor_module) == 1:
            self.actor.actor_module._handle.reshard(True)

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
            log_gpu_memory_usage("After offload actor model during compute_log_prob", logger=logger)

        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_ref_log_prob(self, data: DataProto):
        if self._is_lora:
            # if _is_lora, actor without lora applied is the ref
            data.meta_info['is_lora'] = True
            data = self.compute_log_prob(data)
            # this old_log_probs is in fact ref_log_prob
            data = DataProto.from_dict(tensors={'ref_log_prob': data.batch['old_log_probs']})
            return data
        assert self._is_ref
        # else:
        # otherwise, the class have a standalone ref model
        # Support all hardwares
        data = data.to(get_torch_device().current_device())

        micro_batch_size = self.config.ref.log_prob_micro_batch_size_per_gpu
        data.meta_info["micro_batch_size"] = micro_batch_size
        data.meta_info["temperature"] = self.config.rollout.temperature
        data.meta_info["max_token_len"] = self.config.ref.log_prob_max_token_len_per_gpu
        data.meta_info["use_dynamic_bsz"] = self.config.ref.log_prob_use_dynamic_bsz
        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data)
            output, _ = self.ref_policy.compute_log_prob(data=data, calculate_entropy=False)
            output = DataProto.from_dict(tensors={"ref_log_prob": output})
            output = self.ulysses_sharding_manager.postprocess_data(output)

        output = output.to("cpu")

        # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
        # unshard the root FSDP module
        if self.world_size > 1 and fsdp_version(self.ref_policy.actor_module) == 1:
            self.ref_policy.actor_module._handle.reshard(True)

        return output

    def _lhca_attention(self, batch_dict, seq_len, device):
        """Attention input for one collated micro-batch: the 2D padding mask (causal) or the
        bidi block mask built from the per-sample trajectory / sequence lengths."""
        if self._lhca_bidi:
            from warmup.inputs_bidi import build_block_mask
            return build_block_mask(batch_dict["traj_lens"].to(device), batch_dict["seq_lens"].to(device), seq_len)
        return batch_dict["attention_mask"].to(device)

    def infer_lhca_log_probs(self, samples, num_real_samples, micro_batch, device, collator):
        """No-grad scoring pass over the (padding-included) samples at the current adapter
        weights. Runs with a larger micro-batch than training (no activations retained) and
        returns per-sample log h and per-sample mean NLL for the real samples. Padding is
        kept so every rank runs the same number of forwards (FSDP all-gather is a
        collective). Prints the inference-only wall time on rank 0.
        """
        import time
        import torch.distributed as dist
        infer_micro_batch = max(1, 2 * micro_batch)
        self.lhca_module_fsdp.eval()
        if self.world_size > 1:
            dist.barrier()
        t0 = time.perf_counter()
        log_probs, losses = [], []
        with torch.no_grad():
            for batch_start in range(0, len(samples), infer_micro_batch):
                mb = samples[batch_start:batch_start + infer_micro_batch]
                batch_dict = collator(mb)
                input_ids = batch_dict["input_ids"].to(device)
                labels = batch_dict["labels"].to(device)
                attn = self._lhca_attention(batch_dict, input_ids.size(1), device)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    per_token_nll = self._lhca_forward_loss(input_ids, attn, labels)
                shift_labels = labels[:, 1:].contiguous()
                token_mask = (shift_labels != -100).float()
                sum_nll = (per_token_nll * token_mask).sum(dim=1)
                log_probs.append((-sum_nll).cpu())
                losses.append((sum_nll / token_mask.sum(dim=1).clamp(min=1)).cpu())
                del input_ids, labels, attn, per_token_nll
                get_torch_device().empty_cache()
        if self.world_size > 1:
            get_torch_device().synchronize()
            dist.barrier()
        if self.rank == 0:
            print(f"[LHCA] inference scoring: {time.perf_counter() - t0:.2f}s "
                  f"(mb={infer_micro_batch}, {num_real_samples} real samples)", flush=True)
        self.lhca_module_fsdp.train()
        log_probs = torch.cat(log_probs, dim=0)[:num_real_samples]
        losses = torch.cat(losses, dim=0)[:num_real_samples]
        return log_probs, losses

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_lhca_log_probs(self, data: DataProto):
        """Score each action under hindsight conditioning with the credit adapter and
        return a per-step scalar log h(a_t | s_t, future) (lhca_log_probs). The adapter is
        first refreshed on the samples (one optimizer step per micro-batch), then the scores
        are produced in a separate no-grad pass at the post-training weights.

        Layout: [future | prompt_t | response_t], causal, flash_attention_2, ordinary 2D
        attention_mask (builders from warmup.inputs); with lhca_bidi, [prompt_t | response_t |
        future] under a per-sample block mask (builders from warmup.inputs_bidi).
        """
        assert self._is_actor and self._lhca_enable
        import torch.distributed as dist
        from torch.distributed import ReduceOp
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        if self._lhca_bidi:
            from warmup.inputs_bidi import reconstruct_trajectories, tokenize_samples, LhcaCollator
        else:
            from warmup.inputs import reconstruct_trajectories, tokenize_samples, LhcaCollator

        mcfg = self.config.model
        param_offload = mcfg.get('lhca_param_offload', False)
        micro_batch = mcfg.get('lhca_micro_batch_size', 8)
        device = get_torch_device().current_device()

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)
        if param_offload:
            load_fsdp_model_to_gpu(self.lhca_module_fsdp)
        data = data.to(device)

        # Build one sample per valid (trajectory, step).
        trajectories = reconstruct_trajectories(data, self.tokenizer)
        samples, sample_keys = tokenize_samples(
            trajectories, self.tokenizer, self._lhca_input_type,
            max_length=mcfg.get('lhca_max_length', 4096),
            max_anchor_chars=mcfg.get('lhca_max_anchor_chars', 2000),
        )
        num_real_samples = len(samples)

        # Balance micro-batch count across DP ranks so every rank runs the same number of
        # iterations (FSDP collectives require all ranks to participate). Pad with dummies.
        local_count = torch.tensor([num_real_samples], device=device)
        dist.all_reduce(local_count, op=ReduceOp.MAX)
        max_count = int(local_count.item())
        if max_count == 0:
            max_count = micro_batch
        if max_count % micro_batch != 0:
            max_count += micro_batch - (max_count % micro_batch)
        num_padded = max_count - num_real_samples
        if num_padded > 0:
            pad_len = 128
            for _ in range(num_padded):
                dummy = {
                    "input_ids": torch.zeros(pad_len, dtype=torch.long),
                    "loss_mask": torch.zeros(pad_len, dtype=torch.bool),
                    "weight": 1.0,
                }
                if self._lhca_bidi:
                    dummy["traj_len"] = torch.tensor(pad_len // 2, dtype=torch.long)
                samples.append(dummy)

        # Sync actor weights -> adapter base (LoRA deltas untouched).
        # Full params are gathered one FSDP unit at a time onto CPU and copied into the
        # adapter before the context exits, so only one full CPU copy exists per rank.
        with FSDP.summon_full_params(self.actor_module_fsdp, writeback=False, offload_to_cpu=True):
            actor_state = {
                name.replace("_fsdp_wrapped_module.", ""): param.detach()
                for name, param in self.actor_module_fsdp.named_parameters()
            }
            lhca_state = {}
            for name, param in actor_state.items():
                candidate_base_layer = "base_model.model." + name.replace(".weight", ".base_layer.weight").replace(".bias", ".base_layer.bias")
                candidate_direct = "base_model.model." + name
                if candidate_base_layer in self._lhca_param_names_clean:
                    lhca_state[self._lhca_param_names_clean[candidate_base_layer]] = param
                elif candidate_direct in self._lhca_param_names_clean:
                    lhca_state[self._lhca_param_names_clean[candidate_direct]] = param
            self.lhca_module_fsdp.load_state_dict(lhca_state, strict=False)
            del actor_state, lhca_state

        # Free actor memory for the adapter forward.
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
        if self._is_offload_optimizer:
            offload_fsdp_optimizer(optimizer=self.actor_optimizer)

        self.lhca_module_fsdp.train()
        self.lhca_optimizer.zero_grad()

        collator = LhcaCollator(pad_token_id=self.tokenizer.pad_token_id)

        # Training pass: refresh the adapter on the rollouts, one optimizer step per
        # micro-batch. Every micro-batch's gradient (real or padding) is reduce-scattered into
        # a GLOBAL gradient, so the optimizer step fires on all ranks together.
        train_log_probs, train_losses = [], []
        for batch_start in range(0, len(samples), micro_batch):
            mb = samples[batch_start:batch_start + micro_batch]
            batch_dict = collator(mb)
            input_ids = batch_dict["input_ids"].to(device)
            labels = batch_dict["labels"].to(device)
            weights = batch_dict["weights"].to(device)
            attn = self._lhca_attention(batch_dict, input_ids.size(1), device)

            if self.world_size > 1:
                dist.barrier()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                per_token_nll = self._lhca_forward_loss(input_ids, attn, labels)
                shift_labels = labels[:, 1:].contiguous()
                token_mask = (shift_labels != -100).float()
                sum_nll_per_sample = (per_token_nll.detach() * token_mask).sum(dim=1)
                train_log_probs.append((-sum_nll_per_sample).cpu())
                train_losses.append((sum_nll_per_sample / token_mask.sum(dim=1).clamp(min=1)).cpu())

                if token_mask.sum().item() > 0:
                    weighted_nll = per_token_nll * token_mask * weights.unsqueeze(1)
                    mb_loss = weighted_nll.sum() / (token_mask * weights.unsqueeze(1)).sum()
                    mb_loss.backward()
                else:
                    (per_token_nll.flatten()[0] * 0).backward()
            del input_ids, labels, attn, per_token_nll

            self.lhca_optimizer.step()
            self.lhca_optimizer.zero_grad()
            get_torch_device().empty_cache()

        # Inference pass: authoritative log h at the post-training weights (no grad).
        infer_log_probs, infer_losses = self.infer_lhca_log_probs(
            samples, num_real_samples, micro_batch, device, collator,
        )

        global_indices = torch.tensor(
            [sk["global_row_idx"] for sk in sample_keys[:num_real_samples]], dtype=torch.long
        )
        if num_real_samples > 0:
            train_loss_mean = torch.cat(train_losses, dim=0)[:num_real_samples].mean().item()
            train_lp = torch.cat(train_log_probs, dim=0)[:num_real_samples]
            infer_loss_mean = infer_losses.mean().item()
            infer_loss_var = infer_losses.var(unbiased=False).item() if num_real_samples > 1 else 0.0
            logh_shift = (infer_log_probs - train_lp).mean().item()
        else:
            train_loss_mean = infer_loss_mean = infer_loss_var = logh_shift = 0.0

        output = DataProto.from_dict(
            tensors={"lhca_log_probs": infer_log_probs, "lhca_global_batch_indices": global_indices},
            meta_info={
                "lhca_loss": infer_loss_mean,
                "lhca_train_loss": train_loss_mean,
                "lhca_infer_loss": infer_loss_mean,
                "lhca_infer_loss_var": infer_loss_var,
                "lhca_loss_gap": train_loss_mean - infer_loss_mean,
                "lhca_logh_shift": logh_shift,
                "lhca_num_samples": num_real_samples,
                "lhca_num_padded": num_padded,
            },
        )

        if param_offload:
            offload_fsdp_model_to_cpu(self.lhca_module_fsdp)
        return output.to("cpu")

    def _build_istar_rm_full(self, local_path):
        """Build the separate FULL-parameter implicit-PRM pi_phi.

        A standalone causal LM initialized from the base policy that evolves entirely on its
        own via the refresh in update_and_score_istar; there is no actor->PRM weight sync.
        Every parameter is trainable; causal + flash_attention_2."""
        import types as _types
        import warnings
        from transformers import AutoConfig, AutoModelForCausalLM
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from torch.distributed.fsdp import MixedPrecision

        from verl.utils.model import print_model_size
        from verl.utils.torch_dtypes import PrecisionType

        mcfg = self.config.model

        # Mirror the critic worker: fp32 master weights + MixedPrecision (bf16
        # compute, fp32 reduce) so AdamW is not corrupted by bf16 master weights, and cpu_offload
        # is OFF (FSDP-internal CPUOffload yields wrong grads under the pass-B grad accumulation).
        istar_config = AutoConfig.from_pretrained(
            local_path, trust_remote_code=mcfg.get("trust_remote_code", False),
            attn_implementation="flash_attention_2",
        )
        torch_dtype = PrecisionType.to_dtype(mcfg.get("fsdp_config", {}).get("model_dtype", "fp32")) \
            if mcfg.get("fsdp_config", None) else torch.float32
        load_from = local_path
        # Meta-tensor init: only rank 0 materializes real weights; sync_module_states broadcasts
        # them at FSDP wrap. Avoids 8x fp32 host-RAM at load for a 7B RM.
        init_context = get_init_weight_context_manager(
            use_meta_tensor=not istar_config.tie_word_embeddings, mesh=self.device_mesh)
        with init_context(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            istar_model = AutoModelForCausalLM.from_pretrained(
                load_from, torch_dtype=torch_dtype, config=istar_config,
                trust_remote_code=mcfg.get("trust_remote_code", False),
            )
            istar_model.enable_input_require_grads()
            istar_model.to(torch_dtype)
            istar_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if self.rank == 0:
            print_model_size(istar_model)

        # Fused-logits forward patch (avoid materializing the full (B,S,vocab) logits), with a
        # compiled trunk. Bare AutoModelForCausalLM layout: trunk = istar_model.model, head =
        # istar_model.lm_head.
        from verl.utils.experimental.torch_functional import FusedLinearForPPO
        fused = FusedLinearForPPO(chunk_size=512)
        causal_lm = istar_model

        def _trunk_call(input_ids, attention_mask):
            return causal_lm.model(input_ids=input_ids, attention_mask=attention_mask)[0]

        trunk = torch.compile(_trunk_call, dynamic=True)

        def _forward_for_ppo(self, input_ids=None, attention_mask=None, labels=None, temperature=1.0, **kw):
            hidden = trunk(input_ids, attention_mask)
            shift_labels = labels[:, 1:].contiguous()
            shift_hidden = hidden[:, :-1, :].contiguous()
            safe_ids = shift_labels.clone()
            safe_ids[safe_ids == -100] = 0
            log_probs, _ = fused(
                hidden_states=shift_hidden, vocab_weights=self.lm_head.weight,
                input_ids=safe_ids, temperature=temperature,
            )
            return (-log_probs).masked_fill(shift_labels == -100, 0.0)

        causal_lm.forward = _types.MethodType(_forward_for_ppo, causal_lm)

        param_offload = mcfg.get('istar_param_offload', True)
        mixed_precision = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                                         buffer_dtype=torch.float32)
        wrap_policy = get_fsdp_wrap_policy(module=istar_model, config=None, is_lora=False)
        # cpu_offload=None (see note above); param_offload is handled manually between phases via
        # load/offload_fsdp_* helpers so the RM state does not sit resident during actor-train + vLLM.
        self.istar_module_fsdp = FSDP(
            istar_model,
            cpu_offload=None,
            param_init_fn=init_fn, use_orig_params=True,
            auto_wrap_policy=wrap_policy,
            device_id=get_torch_device().current_device(),
            sharding_strategy=get_sharding_strategy(self.device_mesh),
            mixed_precision=mixed_precision,
            sync_module_states=True, device_mesh=self.device_mesh, forward_prefetch=False,
        )

        self.istar_optimizer = torch.optim.AdamW(
            [p for p in self.istar_module_fsdp.parameters() if p.requires_grad],
            lr=mcfg.get('istar_lr', 1e-6), weight_decay=0.0,
        )

        # Per-token NLL through the outer FSDP module (patched forward above).
        def _forward_nll(input_ids, attention_mask, labels):
            return self.istar_module_fsdp(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

        self._istar_forward_nll = _forward_nll

        # Warm up the (dynamic) compiled forward over powers of 2 so it does not recompile online.
        max_length = mcfg.get('istar_max_length', 4096)
        micro_batch = mcfg.get('istar_micro_batch_size', 4)
        device = get_torch_device().current_device()
        self.istar_module_fsdp.train()
        s = 128
        while s <= max_length:
            dummy_ids = torch.zeros(micro_batch, s, dtype=torch.long, device=device)
            dummy_labels = torch.full((micro_batch, s), -100, dtype=torch.long, device=device)
            dummy_labels[:, 10:20] = 0
            attn = torch.ones(micro_batch, s, dtype=torch.long, device=device)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                per_token_nll = self._istar_forward_nll(dummy_ids, attn, dummy_labels)
                (per_token_nll.flatten()[0] * 0).backward()
            self.istar_optimizer.zero_grad()
            get_torch_device().empty_cache()
            s *= 2
        if self.world_size > 1:
            dist.barrier()

        if param_offload:
            offload_fsdp_model_to_cpu(self.istar_module_fsdp)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_and_score_istar(self, data: DataProto):
        """iStar implicit-PRM refresh + step-reward scoring in one pass over the rank's shard.

        Each row is one env step [prompt_t | response_t]. The PRM pi_phi scores the action
        tokens under plain causal attention; the reference pi_theta_old = old_log_probs from
        the batch. Per-step summed action log-prob s_row = sum_t log pi_phi(a_t); the implicit
        step reward is q_row = beta * (s_row - sum old_log_probs).

        REFRESH (trajectory DPO on within-group pairs) is memory-safe via a detached-DPO
        surrogate with micro-batched gradient accumulation:
          * pass A (no_grad): score every step -> per-trajectory R(tau)=beta*sum_t d_t as
            leaf tensors; build all within-uid-group (pos,neg) pairs; L = mean -log
            sigma(R+ - R-); backward on the tiny (num_traj,) graph gives g_tau = dL/dR_tau
            (exact, constant). Groups with no (success AND failure) contribute no pair.
          * pass B (grad, micro-batched): surrogate = sum_row (beta*g_tau(row)) * s_row,
            backward per micro-batch (grad accumulation), then optimizer.step(). This yields
            the EXACT eto gradient with memory bounded to one micro-batch — no retained
            full-group graph. If the shard has no valid pair, the adapter is not refreshed.
        With istar_prime (meta_info), the loss is PRIME's class-balanced per-step BCE against the
        episode-success label (core_istar.ce_reward_grads) on a length-normalized q, instead of
        the DPO pairs; pass A/B are unchanged.

        Returns per-row rm_scores (bs, R), the step reward placed on the last action token,
        plus the global row indices for scatter-back.
        """
        assert self._is_actor and self._istar_enable
        import numpy as np
        import torch.distributed as dist
        from torch.distributed import ReduceOp
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from verl.trainer.ppo import core_istar

        mcfg = self.config.model
        # algorithm.* knobs are passed through meta_info by the driver (worker cfg has no algorithm).
        beta = float(data.meta_info.get("istar_beta", 0.05))
        prime = bool(data.meta_info.get("istar_prime", False))
        param_offload = mcfg.get('istar_param_offload', True)
        micro_batch = mcfg.get('istar_micro_batch_size', 4)
        device = get_torch_device().current_device()

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)
        if param_offload:
            load_fsdp_model_to_gpu(self.istar_module_fsdp)
            load_fsdp_optimizer(optimizer=self.istar_optimizer, device_id=device)
        data = data.to(device)

        # Free actor memory for the PRM forward/backward.
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
        if self._is_offload_optimizer:
            offload_fsdp_optimizer(optimizer=self.actor_optimizer)

        input_ids = data.batch["input_ids"]              # (bs, P+R)
        attention_mask = data.batch["attention_mask"]    # (bs, P+R)
        responses = data.batch["responses"]              # (bs, R)
        old_log_probs = data.batch["old_log_probs"]      # (bs, R)
        prompt_len = input_ids.size(1) - responses.size(1)
        R = responses.size(1)
        response_mask = attention_mask[:, prompt_len:].to(torch.bool)  # (bs, R)
        num_real = input_ids.size(0)

        traj_uid = data.non_tensor_batch["traj_uid"]
        uid = data.non_tensor_batch["uid"]
        # per-row success label (episode return > 0), one scalar per trajectory.
        R_tau_return = data.batch["token_level_rewards"].sum(dim=-1)  # (bs,)

        # Labels = the action (response) tokens only; prompt and padding are masked to -100 so
        # the NLL forward scores exactly log pi_phi(a_t) and nothing else.
        labels_full = input_ids.clone()
        labels_full[:, :prompt_len] = -100
        resp_labels_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        resp_labels_mask[:, prompt_len:] = response_mask
        labels_full[~resp_labels_mask] = -100

        # Balance micro-batch count across ranks (FSDP forward/backward are collectives).
        local_count = torch.tensor([num_real], device=device)
        dist.all_reduce(local_count, op=ReduceOp.MAX)
        max_count = int(local_count.item())
        if max_count == 0:
            max_count = micro_batch
        if max_count % micro_batch != 0:
            max_count += micro_batch - (max_count % micro_batch)
        num_padded = max_count - num_real

        self.istar_module_fsdp.train()

        def _score_microbatch(start, end):
            """Forward one [start:end) micro-batch (real rows + dummy pad to a fixed width) and
            return (lp_resp (mb,R), n_real). Dummies keep the per-rank collective count equal."""
            n = max(min(end, num_real) - start, 0)
            width = end - start
            if n == width:
                ids_mb, attn_mb, lab_mb = input_ids[start:end], attention_mask[start:end], labels_full[start:end]
            else:
                real = slice(start, start + n)
                pad = width - n
                ids_mb = torch.cat([input_ids[real], torch.zeros(pad, prompt_len + R, dtype=torch.long, device=device)])
                attn_mb = torch.cat([attention_mask[real], torch.ones(pad, prompt_len + R, dtype=torch.long, device=device)])
                lab_pad = torch.full((pad, prompt_len + R), -100, dtype=torch.long, device=device)
                lab_pad[:, prompt_len:prompt_len + 2] = 0  # >=1 valid label so the loss is finite
                lab_mb = torch.cat([labels_full[real], lab_pad]) if n else lab_pad
            per_token_nll = self._istar_forward_nll(ids_mb, attn_mb, lab_mb)  # (mb, S-1)
            # response token r (abs P+r) is predicted from shifted index P-1+r.
            lp_resp = (-per_token_nll)[:, prompt_len - 1: prompt_len - 1 + R]  # (mb, R)
            return lp_resp, n

        # ---- pass A: no-grad scoring -> per-step summed action log-prob s_row ----
        # s_row[i] = sum_t log pi_phi(a_t) for step i. No graph is kept: this pass only
        # produces the scalar rewards the DPO loss and rm_scores are built from.
        s_row = torch.zeros(max_count, device=device)
        with torch.no_grad():
            for start in range(0, max_count, micro_batch):
                end = min(start + micro_batch, max_count)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    lp_resp, n = _score_microbatch(start, end)
                if n:
                    rmask = response_mask[start:start + n].to(lp_resp.dtype)
                    s_row[start:start + n] = (lp_resp[:n] * rmask).sum(dim=1)
                get_torch_device().empty_cache()

        s_row_real = s_row[:num_real].float()
        old_lp_row = (old_log_probs * response_mask.to(old_log_probs.dtype)).sum(dim=1).float()  # (bs,)
        q_row = beta * (s_row_real - old_lp_row)  # (bs,) detached implicit step reward

        dpo_loss_val, num_pairs, ce_loss_val, ce_bal_acc = 0.0, 0, 0.0, 0.0
        if prime:
            # PRIME: class-balanced per-step BCE against the episode-success label of the step's
            # trajectory. q is length-normalized: the row's summed log-ratio is rescaled by
            # (global mean response length / row length), keeping the summed reward's average
            # scale while removing its dependence on the row's own length. Global row, success
            # and token counts are the only cross-rank quantities; did_refresh is True on every
            # rank, keeping the pass-B collectives in lockstep.
            success_row = (R_tau_return > 0).float()
            n_tok = response_mask.sum(dim=1).clamp(min=1).float()
            counts = torch.tensor([float(num_real), float(success_row.sum().item()),
                                   float(n_tok.sum().item())], device=device)
            dist.all_reduce(counts)
            n_global, n_pos_global = int(counts[0].item()), int(counts[1].item())
            len_scale = (counts[2] / max(n_global, 1)) / n_tok  # (bs,)
            q_row = q_row * len_scale
            g_row, loss_sum, num_tp, num_tn = core_istar.ce_reward_grads(
                q_row, success_row, n_global, n_pos_global)
            ce_stats = torch.tensor([loss_sum, num_tp, num_tn], device=device)
            dist.all_reduce(ce_stats)
            ce_loss_val = float(ce_stats[0].item()) / max(n_global, 1)
            n_neg_global = n_global - n_pos_global
            recalls = []
            if n_pos_global:
                recalls.append(float(ce_stats[1].item()) / n_pos_global)
            if n_neg_global:
                recalls.append(float(ce_stats[2].item()) / n_neg_global)
            ce_bal_acc = sum(recalls) / max(len(recalls), 1)
            coef = beta * len_scale * g_row  # dL/ds_row = dL/dq_row * beta * len_scale
            did_refresh = n_global > 0
        else:
            # Per-trajectory detached reward R(tau) = beta * sum_t (s_t - old_lp_t). Each rank holds
            # only its shard's rows, and a trajectory may straddle ranks, so we gather PARTIAL sums
            # and reduce globally.
            d_row = s_row_real - old_lp_row
            local_traj = {}   # tid -> [partial sum_t (s-old_lp), partial step count, group_uid, success]
            for tid in dict.fromkeys(traj_uid.tolist()):
                rows = np.where(traj_uid == tid)[0]
                local_traj[tid] = [float(d_row[rows].sum().item()), int(rows.size),
                                   uid[rows[0]], bool(R_tau_return[rows[0]].item() > 0)]

            # All-gather the tiny per-trajectory scalars (~one float + count + label per trajectory) so
            # every rank sees the FULL set of groups. Pairing is then global — no dependence on which
            # rank holds a trajectory — and reducing partials reconstructs the true R(tau) for straddlers.
            if self.world_size > 1:
                gathered = [None] * self.world_size
                dist.all_gather_object(gathered, local_traj)
            else:
                gathered = [local_traj]
            traj_sum, traj_cnt, traj_group, traj_success = {}, {}, {}, {}
            for gdict in gathered:
                for tid, (psum, pcnt, grp, succ) in gdict.items():
                    traj_sum[tid] = traj_sum.get(tid, 0.0) + psum
                    traj_cnt[tid] = traj_cnt.get(tid, 0) + pcnt
                    traj_group[tid], traj_success[tid] = grp, succ
            traj_R = {tid: beta * traj_sum[tid] for tid in traj_sum}

            # eto DPO loss over within-group (pos,neg) pairs -> g_tau = dL/dR_tau (tiny scalar graph).
            # g_tau is the only thing that carries the cross-trajectory coupling; everything after is
            # per-row, so the model never needs the whole group's graph in memory at once. Because it
            # is computed over the gathered global set, num_pairs/g_tau are identical on every rank.
            g_tau, dpo_loss_val, num_pairs = core_istar.eto_reward_grads(
                traj_R, traj_group, traj_success, device,
            )
            # did_refresh is identical across ranks (num_pairs is global); a rank whose local rows
            # are all in no pair just applies zero coefficients but still runs every forward/backward.
            did_refresh = num_pairs > 0
            if did_refresh:
                coef = beta * torch.tensor([g_tau[t] for t in traj_uid], device=device)  # (bs,)

        # ---- pass B: micro-batched grad surrogate = sum_row coef_row * s_row ----
        # coef_row = beta * dL/dq_row (eto: beta*g_tau; PRIME: beta*(sigma(q)-y)/N). The loss
        # gradient needs the whole batch scored (pass A), but given coef the surrogate backprops
        # the EXACT gradient one micro-batch at a time, with no retained full-batch graph.
        if did_refresh:
            self.istar_optimizer.zero_grad()
            for start in range(0, max_count, micro_batch):
                end = min(start + micro_batch, max_count)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    lp_resp, n = _score_microbatch(start, end)
                    if n:
                        rmask = response_mask[start:start + n].to(lp_resp.dtype)
                        s_mb = (lp_resp[:n] * rmask).sum(dim=1)  # (n,)
                        surrogate = (coef[start:start + n] * s_mb).sum()
                    else:  # pure-pad micro-batch: zero-grad backward to match collectives
                        surrogate = lp_resp.flatten()[0] * 0
                    surrogate.backward()
                get_torch_device().empty_cache()
            # Clip the PRM grad-norm (max norm 10).
            self.istar_module_fsdp.clip_grad_norm_(10.0)
            self.istar_optimizer.step()
            self.istar_optimizer.zero_grad()

        # ---- rm_scores: whole-step reward on the last valid action token ----
        rm_scores = torch.zeros(num_real, R, device=device)
        has_resp = response_mask.any(dim=1)
        last_idx = response_mask.float().cumsum(dim=1).argmax(dim=1)  # last True per row
        rows = torch.arange(num_real, device=device)[has_resp]
        rm_scores[rows, last_idx[has_resp]] = q_row[has_resp]

        global_indices = data.batch["_istar_global_row_idx"].long()
        output = DataProto.from_dict(
            tensors={"rm_scores": rm_scores.cpu(), "istar_global_batch_indices": global_indices.cpu()},
            meta_info={
                "istar_dpo_loss": dpo_loss_val,
                "istar_num_pairs": num_pairs,
                "istar_ce_loss": ce_loss_val,
                "istar_ce_bal_acc": ce_bal_acc,
                "istar_num_samples": num_real,
                "istar_did_refresh": did_refresh,
                "istar_mean_q": float(q_row.mean().item()) if num_real else 0.0,
            },
        )
        if param_offload:
            offload_fsdp_model_to_cpu(self.istar_module_fsdp)
            offload_fsdp_optimizer(optimizer=self.istar_optimizer)
        return output.to("cpu")

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        # only support save and load ckpt for actor
        assert self._is_actor

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)

        self.checkpoint_manager.save_checkpoint(local_path=local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep)
        dist.barrier()

        if self._is_lora and isinstance(self.actor_module, PeftModel):
            lora_save_path = os.path.join(local_path, "lora_adapter")
            peft_config = {}
            if dist.get_rank() == 0:
                os.makedirs(lora_save_path, exist_ok=True)
                peft_config = asdict(self.actor_module.peft_config.get('default', {}))
                peft_config['task_type'] = peft_config['task_type'].value
                peft_config['peft_type'] = peft_config['peft_type'].value
                peft_config['target_modules'] = list(peft_config['target_modules'])
            try:
                if isinstance(self.actor_module_fsdp, FSDP):
                    self.actor_module_fsdp = self.actor_module_fsdp.cuda()
                    lora_params = layered_summon_lora_params(self.actor_module_fsdp)
                    if dist.get_rank() == 0:
                        save_file(lora_params, os.path.join(lora_save_path, "adapter_model.safetensors"))
                        with open(os.path.join(lora_save_path, "adapter_config.json"), "w", encoding='utf-8') as f:
                            json.dump(peft_config, f, ensure_ascii=False, indent=4)
            except Exception as e:
                if dist.get_rank() == 0:
                    print(f"[rank-{self.rank}]: Save LoRA Adapter Error ({e})")

            dist.barrier()
            if dist.get_rank() == 0:
                print(f"[rank-{self.rank}]: Saved LoRA adapter to: {lora_save_path}")

        if self._lhca_enable or self._istar_enable:
            self._save_credit_adapter(local_path)

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)

    def _credit_adapter_handles(self):
        """(module, optimizer, param_offload) for the active credit adapter (lhca or istar)."""
        if self._lhca_enable:
            return self.lhca_module_fsdp, self.lhca_optimizer, self.config.model.get('lhca_param_offload', True)
        return self.istar_module_fsdp, self.istar_optimizer, self.config.model.get('istar_param_offload', True)

    def _save_credit_adapter(self, local_path):
        """Persist the credit model's trainable weights + optimizer state as per-rank sharded
        files under local_path/credit_adapter, so the online-refreshed weights and their Adam
        moments survive preemption/resume. For the LHCA adapter only the LoRA params are saved
        (the base is re-synced from the actor every step); the iStar PRM is saved in full."""
        from torch.distributed.fsdp import ShardedOptimStateDictConfig, ShardedStateDictConfig, StateDictType

        from verl.utils.fsdp_utils import get_fsdp_state_ctx

        module, optimizer, param_offload = self._credit_adapter_handles()
        if param_offload:
            load_fsdp_model_to_gpu(module)

        adapter_dir = os.path.join(local_path, "credit_adapter")
        os.makedirs(adapter_dir, exist_ok=True)
        state_dict_cfg = ShardedStateDictConfig(offload_to_cpu=True if is_cuda_available else False)
        optim_cfg = ShardedOptimStateDictConfig(offload_to_cpu=True if is_cuda_available else False)
        with get_fsdp_state_ctx(module, StateDictType.SHARDED_STATE_DICT, state_dict_cfg, optim_cfg):
            state = module.state_dict() if self._istar_enable else {k: v for k, v in module.state_dict().items() if "lora_" in k}
            optim_state = optimizer.state_dict()
        model_path = os.path.join(adapter_dir, f"model_world_size_{self.world_size}_rank_{self.rank}.pt")
        optim_path = os.path.join(adapter_dir, f"optim_world_size_{self.world_size}_rank_{self.rank}.pt")
        torch.save(state, model_path)
        torch.save(optim_state, optim_path)
        dist.barrier()
        if self.rank == 0:
            print(f"[rank-{self.rank}]: Saved credit adapter (weights+optim) to: {adapter_dir}", flush=True)

        if param_offload:
            offload_fsdp_model_to_cpu(module)

    def _load_credit_adapter(self, local_path):
        """Restore the credit adapter's LoRA weights + optimizer state saved by
        _save_credit_adapter, overriding the warm-start init done in init_model. No-op if the
        checkpoint has no credit_adapter dir (e.g. resuming a run that predates this)."""
        from torch.distributed.fsdp import ShardedOptimStateDictConfig, ShardedStateDictConfig, StateDictType

        from verl.utils.fsdp_utils import get_fsdp_state_ctx

        module, optimizer, param_offload = self._credit_adapter_handles()
        adapter_dir = os.path.join(local_path, "credit_adapter")
        model_path = os.path.join(adapter_dir, f"model_world_size_{self.world_size}_rank_{self.rank}.pt")
        optim_path = os.path.join(adapter_dir, f"optim_world_size_{self.world_size}_rank_{self.rank}.pt")
        if not os.path.exists(model_path):
            if self.rank == 0:
                print(f"[credit adapter] no saved adapter at {adapter_dir}; keeping warm-start init", flush=True)
            return

        if param_offload:
            load_fsdp_model_to_gpu(module)
        lora_state = torch.load(model_path, weights_only=False)
        optim_state = torch.load(optim_path, weights_only=False)
        state_dict_cfg = ShardedStateDictConfig(offload_to_cpu=True if is_cuda_available else False)
        optim_cfg = ShardedOptimStateDictConfig(offload_to_cpu=True if is_cuda_available else False)
        with get_fsdp_state_ctx(module, StateDictType.SHARDED_STATE_DICT, state_dict_cfg, optim_cfg):
            module.load_state_dict(lora_state, strict=False)
            optimizer.load_state_dict(optim_state)
        if param_offload:
            offload_fsdp_model_to_cpu(module)
            if self._istar_enable:
                offload_fsdp_optimizer(optimizer=optimizer)
        if self.rank == 0:
            print(f"[rank-{self.rank}]: Loaded credit adapter (weights+optim) from: {adapter_dir}", flush=True)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False, skip_optim=False):
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)

        self.checkpoint_manager.load_checkpoint(local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load, skip_optim=skip_optim)

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)

        if self._is_offload_optimizer:
            offload_fsdp_optimizer(self.actor_optimizer)

        if self._lhca_enable or self._istar_enable:
            self._load_credit_adapter(local_path)


class CriticWorker(Worker):
    def __init__(self, config):
        super().__init__()
        import torch.distributed

        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend="nccl" if is_cuda_available else "hccl")
        self.config = config

        # build device mesh for Ulysses Sequence Parallel
        world_size = torch.distributed.get_world_size()
        from torch.distributed.device_mesh import init_device_mesh

        fsdp_size = self.config.model.fsdp_config.fsdp_size
        self.device_mesh = create_device_mesh(world_size=world_size, fsdp_size=fsdp_size)

        self.ulysses_device_mesh = None
        self.ulysses_sequence_parallel_size = self.config.get("ulysses_sequence_parallel_size", 1)
        dp = world_size // self.ulysses_sequence_parallel_size
        if self.ulysses_sequence_parallel_size > 1:
            self.ulysses_device_mesh = init_device_mesh(device_name, mesh_shape=(dp, self.ulysses_sequence_parallel_size), mesh_dim_names=["dp", "sp"])

        self.ulysses_sharding_manager = FSDPUlyssesShardingManager(self.ulysses_device_mesh)

        # set FSDP offload params
        self._is_offload_param = self.config.model.fsdp_config.param_offload
        self._is_offload_optimizer = self.config.model.fsdp_config.optimizer_offload

        # normalize config
        self.config.ppo_mini_batch_size *= self.config.rollout_n
        self.config.ppo_mini_batch_size //= torch.distributed.get_world_size() // self.ulysses_sequence_parallel_size
        if self.config.ppo_micro_batch_size is not None:
            self.config.ppo_micro_batch_size //= torch.distributed.get_world_size() // self.ulysses_sequence_parallel_size
            self.config.forward_micro_batch_size //= torch.distributed.get_world_size() // self.ulysses_sequence_parallel_size
            self.config.ppo_micro_batch_size_per_gpu = self.config.ppo_micro_batch_size
            self.config.forward_micro_batch_size_per_gpu = self.config.forward_micro_batch_size

        if self.config.ppo_micro_batch_size_per_gpu is not None:
            assert self.config.ppo_mini_batch_size % self.config.ppo_micro_batch_size_per_gpu == 0, f"normalized ppo_mini_batch_size {self.config.ppo_mini_batch_size} should be divisible by ppo_micro_batch_size_per_gpu {self.config.ppo_micro_batch_size_per_gpu}"
            assert self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu > 0, f"normalized ppo_mini_batch_size {self.config.ppo_mini_batch_size} should be larger than ppo_micro_batch_size_per_gpu {self.config.ppo_micro_batch_size_per_gpu}"
        self._is_lora = self.config.model.get('lora_rank', 0) > 0

    def _build_critic_model_optimizer(self, config):
        # the following line is necessary
        from torch import optim
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from torch.distributed.fsdp import MixedPrecision

        from verl.utils.model import print_model_size
        from verl.utils.torch_dtypes import PrecisionType

        use_shm = config.model.get('use_shm', False)
        local_path = copy_to_local(config.model.path, use_shm=use_shm)
        # note that the tokenizer between actor and critic may be different. So override tokenizer info with actor info
        # using random initialized model from any architecture. May not be the same as Actor.

        tokenizer_path = copy_to_local(config.model.tokenizer_path, use_shm=use_shm)
        self.tokenizer = hf_tokenizer(tokenizer_path, trust_remote_code=config.model.get("trust_remote_code", False))
        self.processor = hf_processor(tokenizer_path, trust_remote_code=config.model.get("trust_remote_code", False))

        from omegaconf import OmegaConf

        override_config = OmegaConf.to_container(self.config.model.get("override_config", OmegaConf.create()))
        override_config_kwargs = {
            "bos_token_id": self.tokenizer.bos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        override_config_kwargs.update(override_config)
        if self.rank == 0:
            print(f"Critic overriding config {override_config_kwargs}")

        torch_dtype = self.config.model.fsdp_config.get("model_dtype", "fp32")
        torch_dtype = PrecisionType.to_dtype(torch_dtype)

        from transformers import AutoConfig, AutoModelForTokenClassification

        critic_model_config = AutoConfig.from_pretrained(local_path, attn_implementation="flash_attention_2", trust_remote_code=config.model.get("trust_remote_code", False))
        critic_model_config.num_labels = 1
        # patch for kimi-vl
        if getattr(critic_model_config, "model_type", None) == "kimi_vl":
            critic_model_config.text_config.topk_method = "greedy"

        init_context = get_init_weight_context_manager(use_meta_tensor=not critic_model_config.tie_word_embeddings, mesh=self.device_mesh)

        with init_context(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            critic_model_config.classifier_dropout = 0.0
            critic_model_config.hidden_dropout = "0"
            critic_module = AutoModelForTokenClassification.from_pretrained(
                pretrained_model_name_or_path=local_path,
                torch_dtype=torch_dtype,
                config=critic_model_config,
                trust_remote_code=config.model.get("trust_remote_code", False),
            )

            use_remove_padding = config.model.get("use_remove_padding", False)

            apply_monkey_patch(
                model=critic_module,
                use_remove_padding=use_remove_padding,
                ulysses_sp_size=self.ulysses_sequence_parallel_size,
            )

            # some parameters may not in torch_dtype
            critic_module.to(torch_dtype)

            if config.model.get("enable_gradient_checkpointing", False):
                critic_module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        
        if self._is_lora:
            print("Applying LoRA to critic module")
            critic_module.enable_input_require_grads()
            # Convert config to regular Python types before creating PEFT model
            lora_config = {
                'task_type': TaskType.CAUSAL_LM,
                'r': self.config.model.lora_rank,
                'lora_alpha': self.config.model.lora_alpha,
                'target_modules': convert_to_regular_types(self.config.model.target_modules),
                'bias': "none",
            }
            critic_module = get_peft_model(critic_module, LoraConfig(**lora_config))

        if self.rank == 0:
            print_model_size(critic_module)

        self.critic_model_config = critic_model_config

        fsdp_config = self.config.model.fsdp_config
        mixed_precision_config = fsdp_config.get("mixed_precision", None)
        if mixed_precision_config is not None:
            param_dtype = PrecisionType.to_dtype(mixed_precision_config.get("param_dtype", "bf16"))
            reduce_dtype = PrecisionType.to_dtype(mixed_precision_config.get("reduce_dtype", "fp32"))
            buffer_dtype = PrecisionType.to_dtype(mixed_precision_config.get("buffer_dtype", "fp32"))
        else:
            param_dtype = torch.bfloat16
            reduce_dtype = torch.float32
            buffer_dtype = torch.float32

        mixed_precision = MixedPrecision(param_dtype=param_dtype, reduce_dtype=reduce_dtype, buffer_dtype=buffer_dtype)

        auto_wrap_policy = get_fsdp_wrap_policy(module=critic_module, config=self.config.model.fsdp_config.wrap_policy, is_lora=self.config.model.get('lora_rank', 0) > 0)

        log_gpu_memory_usage("Before critic FSDP", logger=None)

        fsdp_mesh = self.device_mesh
        sharding_strategy = get_sharding_strategy(fsdp_mesh)

        # Note: We force turn off CPUOffload for critic because it causes incorrect results when using grad accumulation
        if config.strategy == "fsdp":
            critic_module = FSDP(
                critic_module,
                param_init_fn=init_fn,
                use_orig_params=False,
                auto_wrap_policy=auto_wrap_policy,
                device_id=get_torch_device().current_device(),
                sharding_strategy=sharding_strategy,
                mixed_precision=mixed_precision,
                sync_module_states=True,
                forward_prefetch=False,
                device_mesh=self.device_mesh,
                cpu_offload=None,
            )
        elif config.strategy == "fsdp2":
            assert CPUOffloadPolicy is not None, "PyTorch version >= 2.4 is required for using fully_shard API (FSDP2)"
            mp_policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce_dtype, cast_forward_inputs=True)
            offload_policy = None
            if fsdp_config.offload_policy:
                self._is_offload_param = False
                self._is_offload_optimizer = False
                offload_policy = CPUOffloadPolicy(pin_memory=True)

            fsdp_kwargs = {
                "mesh": fsdp_mesh,
                "mp_policy": mp_policy,
                "offload_policy": offload_policy,
                "reshard_after_forward": fsdp_config.reshard_after_forward,
            }
            full_state = critic_module.state_dict()
            apply_fsdp2(critic_module, fsdp_kwargs, fsdp_config)
            fsdp2_load_full_state_dict(critic_module, full_state, fsdp_mesh, offload_policy)
        else:
            raise NotImplementedError(f"Unknown strategy {config.strategy}")

        if config.model.get("enable_activation_offload", False):
            enable_gradient_checkpointing = config.model.get("enable_gradient_checkpointing", False)
            enable_activation_offloading(critic_module, config.strategy, enable_gradient_checkpointing)

        log_gpu_memory_usage("After critic FSDP", logger=None)

        critic_optimizer = optim.AdamW(
            critic_module.parameters(),
            lr=config.optim.lr,
            betas=config.optim.get("betas", (0.9, 0.999)),
            weight_decay=config.optim.get("weight_decay", 1e-2),
        )

        total_steps = config.optim.get("total_training_steps", 0)
        num_warmup_steps = int(config.optim.get("lr_warmup_steps", -1))
        warmup_style = config.optim.get("warmup_style", "constant")
        if num_warmup_steps < 0:
            num_warmup_steps_ratio = config.optim.get("lr_warmup_steps_ratio", 0.0)
            num_warmup_steps = int(num_warmup_steps_ratio * total_steps)

        print(f"Total steps: {total_steps}, num_warmup_steps: {num_warmup_steps}")

        from verl.utils.torch_functional import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup

        if warmup_style == "constant":
            critic_lr_scheduler = get_constant_schedule_with_warmup(optimizer=critic_optimizer, num_warmup_steps=num_warmup_steps)
        elif warmup_style == "cosine":
            critic_lr_scheduler = get_cosine_schedule_with_warmup(optimizer=critic_optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=total_steps)
        else:
            raise NotImplementedError(f"Warmup style {warmup_style} is not supported")

        return critic_module, critic_optimizer, critic_lr_scheduler

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        # This is used to import external_lib into the huggingface systems
        import_external_libs(self.config.model.get("external_lib", None))

        from verl.workers.critic import DataParallelPPOCritic

        self.critic_module, self.critic_optimizer, self.critic_lr_scheduler = self._build_critic_model_optimizer(self.config)

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)
            log_gpu_memory_usage("After offload critic model during init", logger=logger)
        if self._is_offload_optimizer:
            offload_fsdp_optimizer(optimizer=self.critic_optimizer)
            log_gpu_memory_usage("After offload critic optimizer during init", logger=logger)

        self.critic = DataParallelPPOCritic(config=self.config, critic_module=self.critic_module, critic_optimizer=self.critic_optimizer)

        self.flops_counter = FlopsCounter(self.critic_model_config)
        self.checkpoint_manager = FSDPCheckpointManager(
            model=self.critic_module,
            optimizer=self.critic_optimizer,
            lr_scheduler=self.critic_lr_scheduler,
            processing_class=self.processor if self.processor is not None else self.tokenizer,
            checkpoint_contents=self.config.checkpoint.contents,
        )

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_values(self, data: DataProto):
        # Support all hardwares
        data = data.to(get_torch_device().current_device())

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.critic_module)
        micro_batch_size = self.config.forward_micro_batch_size_per_gpu
        data.meta_info["micro_batch_size"] = micro_batch_size
        data.meta_info["max_token_len"] = self.config.forward_max_token_len_per_gpu
        data.meta_info["use_dynamic_bsz"] = self.config.use_dynamic_bsz
        # perform forward computation
        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data=data)
            values = self.critic.compute_values(data=data)
            output = DataProto.from_dict(tensors={"values": values})
            output = self.ulysses_sharding_manager.postprocess_data(data=output)

        output = output.to("cpu")
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)
        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_critic(self, data: DataProto):
        # Support all hardwares
        data = data.to(get_torch_device().current_device())
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.critic_module)
        if self._is_offload_optimizer:
            load_fsdp_optimizer(optimizer=self.critic_optimizer, device_id=get_torch_device().current_device())

        # perform forward computation
        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data=data)

            with Timer(name="update_critic", logger=None) as timer:
                metrics = self.critic.update_critic(data=data)
            delta_time = timer.last

            global_num_tokens = data.meta_info["global_token_num"]
            estimated_flops, promised_flops = self.flops_counter.estimate_flops(global_num_tokens, delta_time)
            metrics["perf/mfu/critic"] = estimated_flops * self.config.ppo_epochs / promised_flops / self.world_size

            self.critic_lr_scheduler.step()
            lr = self.critic_lr_scheduler.get_last_lr()[0]
            metrics["critic/lr"] = lr

            output = DataProto(batch=None, meta_info={"metrics": metrics})
            output = self.ulysses_sharding_manager.postprocess_data(data=output)

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)
        if self._is_offload_optimizer:
            offload_fsdp_optimizer(optimizer=self.critic_optimizer)

        output = output.to("cpu")
        return output

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        import torch

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.critic_module)

        self.checkpoint_manager.save_checkpoint(local_path=local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep)

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=True):
        import torch

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.critic_module)

        self.checkpoint_manager.load_checkpoint(local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load)

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)

        if self._is_offload_optimizer:
            offload_fsdp_optimizer(self.critic_optimizer)


# TODO(sgm): we may need to extract it to dp_reward_model.py
class RewardModelWorker(Worker):
    """
    Note that we only implement the reward model that is subclass of AutoModelForTokenClassification.
    """

    def __init__(self, config):
        super().__init__()
        import torch.distributed

        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend="nccl" if is_cuda_available else "hccl")
        self.config = config

        # build device mesh for Ulysses Sequence Parallel
        world_size = torch.distributed.get_world_size()
        from torch.distributed.device_mesh import init_device_mesh

        fsdp_size = self.config.model.fsdp_config.fsdp_size
        self.device_mesh = create_device_mesh(world_size=world_size, fsdp_size=fsdp_size)

        self.ulysses_device_mesh = None
        self.ulysses_sequence_parallel_size = self.config.get("ulysses_sequence_parallel_size", 1)
        dp = world_size // self.ulysses_sequence_parallel_size
        if self.ulysses_sequence_parallel_size > 1:
            self.ulysses_device_mesh = init_device_mesh(device_name, mesh_shape=(dp, self.ulysses_sequence_parallel_size), mesh_dim_names=["dp", "sp"])

        self.ulysses_sharding_manager = FSDPUlyssesShardingManager(self.ulysses_device_mesh)

        self.use_remove_padding = self.config.model.get("use_remove_padding", False)

        # normalize config
        if self.config.micro_batch_size is not None:
            self.config.micro_batch_size //= torch.distributed.get_world_size()
            self.config.micro_batch_size_per_gpu = self.config.micro_batch_size

    def _build_model(self, config):
        # the following line is necessary
        from torch.distributed.fsdp import CPUOffload
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from transformers import AutoConfig, AutoModelForTokenClassification

        use_shm = config.model.get('use_shm', False)
        # download the checkpoint from hdfs
        local_path = copy_to_local(config.model.path, use_shm=use_shm)

        if self.config.model.input_tokenizer is None:
            self._do_switch_chat_template = False
        else:
            self._do_switch_chat_template = True
            input_tokenizer_local_path = copy_to_local(config.model.input_tokenizer, use_shm=use_shm)
            self.input_tokenizer = hf_tokenizer(input_tokenizer_local_path, trust_remote_code=config.model.get("trust_remote_code", False))
            self.tokenizer = hf_tokenizer(local_path, trust_remote_code=config.model.get("trust_remote_code", False))

        trust_remote_code = config.model.get("trust_remote_code", False)
        model_config = AutoConfig.from_pretrained(local_path, trust_remote_code=trust_remote_code)
        model_config.num_labels = 1

        # note that we have to create model in fp32. Otherwise, the optimizer is in bf16, which is incorrect
        init_context = get_init_weight_context_manager(use_meta_tensor=not model_config.tie_word_embeddings, mesh=self.device_mesh)

        with init_context(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model_config.classifier_dropout = 0.0
            reward_module = AutoModelForTokenClassification.from_pretrained(
                pretrained_model_name_or_path=local_path,
                config=model_config,
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
                trust_remote_code=trust_remote_code,
            )

            apply_monkey_patch(
                model=reward_module,
                use_remove_padding=config.model.get("use_remove_padding", False),
                ulysses_sp_size=self.ulysses_sequence_parallel_size,
            )

            reward_module.to(torch.bfloat16)

        auto_wrap_policy = get_fsdp_wrap_policy(module=reward_module, config=self.config.model.fsdp_config)

        fsdp_mesh = self.device_mesh
        sharding_strategy = get_sharding_strategy(fsdp_mesh)

        if config.strategy == "fsdp":
            reward_module = FSDP(
                reward_module,
                param_init_fn=init_fn,
                use_orig_params=False,
                auto_wrap_policy=auto_wrap_policy,
                device_id=get_torch_device().current_device(),
                sharding_strategy=sharding_strategy,  # zero3
                sync_module_states=True,
                cpu_offload=CPUOffload(offload_params=True),
                forward_prefetch=False,
                device_mesh=self.device_mesh,
            )
        elif config.strategy == "fsdp2":
            assert CPUOffloadPolicy is not None, "PyTorch version >= 2.4 is required for using fully_shard API (FSDP2)"
            cpu_offload = CPUOffloadPolicy(pin_memory=True)
            fsdp_kwargs = {
                "mesh": fsdp_mesh,
                "offload_policy": cpu_offload,
                "reshard_after_forward": config.model.fsdp_config.reshard_after_forward,
            }
            full_state = reward_module.state_dict()
            apply_fsdp2(reward_module, fsdp_kwargs, config.model.fsdp_config)
            fsdp2_load_full_state_dict(reward_module, full_state, fsdp_mesh, cpu_offload)
        else:
            raise NotImplementedError(f"Unknown strategy: {config.strategy}")
        return reward_module

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        # This is used to import external_lib into the huggingface systems
        import_external_libs(self.config.model.get("external_lib", None))
        self.reward_module = self._build_model(config=self.config)

    def _forward_micro_batch(self, micro_batch):
        if is_cuda_available:
            from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
        elif is_npu_available:
            from transformers.integrations.npu_flash_attention import pad_input, unpad_input, rearrange, index_first_axis

        from verl.utils.ulysses import gather_outpus_and_unpad, ulysses_pad_and_slice_inputs

        with torch.no_grad(), torch.autocast(device_type=device_name, dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]

            if self.use_remove_padding:
                input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                position_ids_rmpad = index_first_axis(rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices).transpose(0, 1)

                # pad and slice the inputs if sp > 1
                if self.ulysses_sequence_parallel_size > 1:
                    input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(input_ids_rmpad, position_ids_rmpad, sp_size=self.ulysses_sequence_parallel_size)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                output = self.reward_module(input_ids=input_ids_rmpad, attention_mask=None, position_ids=position_ids_rmpad, use_cache=False)  # prevent model thinks we are generating
                reward_rmpad = output.logits
                reward_rmpad = reward_rmpad.squeeze(0)  # (total_nnz)

                # gather output if sp > 1
                if self.ulysses_sequence_parallel_size > 1:
                    reward_rmpad = gather_outpus_and_unpad(reward_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size)

                # pad it back
                rm_score = pad_input(reward_rmpad, indices=indices, batch=batch_size, seqlen=seqlen).squeeze(-1)
            else:
                output = self.reward_module(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False)
                rm_score = output.logits  # (batch_size, seq_len, 1)
                rm_score = rm_score.squeeze(-1)

            # extract the result of the last valid token
            eos_mask_idx = torch.argmax(position_ids * attention_mask, dim=-1)  # (bsz,)
            rm_score = rm_score[torch.arange(batch_size), eos_mask_idx]
            return rm_score

    def _expand_to_token_level(self, data: DataProto, scores: torch.Tensor):
        batch_size = data.batch.batch_size[0]
        # expand as token_level_reward
        attention_mask = data.batch["attention_mask"]
        position_ids = data.batch["position_ids"]
        response_length = data.batch["responses"].shape[-1]
        eos_mask_idx = torch.argmax(position_ids * attention_mask, dim=-1)  # (bsz,)
        token_level_scores = torch.zeros_like(attention_mask, dtype=scores.dtype)  # (bsz, seqlen)
        token_level_scores[torch.arange(batch_size), eos_mask_idx] = scores

        # select the response part
        token_level_scores = token_level_scores[:, -response_length:]

        return token_level_scores

    def _switch_chat_template(self, data: DataProto):
        src_max_length = data.batch["attention_mask"].shape[-1]

        src_tokenizer = self.input_tokenizer
        target_tokenizer = self.tokenizer

        rm_input_ids = []
        rm_attention_mask = []

        for i in range(data.batch.batch_size[0]):
            # extract raw prompt
            if isinstance(data.non_tensor_batch["raw_prompt"][i], list):
                chat: list = data.non_tensor_batch["raw_prompt"][i]
            else:
                chat: list = data.non_tensor_batch["raw_prompt"][i].tolist()

            # extract response
            response_ids = data.batch["responses"][i]
            response_length = response_ids.shape[-1]
            valid_response_length = data.batch["attention_mask"][i][-response_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            response = src_tokenizer.decode(valid_response_ids)
            # remove bos and eos
            response = response.replace(src_tokenizer.eos_token, "")

            chat.append({"role": "assistant", "content": response})

            prompt_with_chat_template = target_tokenizer.apply_chat_template(chat, add_generation_prompt=False, tokenize=False)
            if self.rank == 0 and i == 0:
                # for debugging purpose
                print(f"Switch template. chat: {prompt_with_chat_template}")

            # the maximum length is actually determined by the reward model itself
            max_length = self.config.get("max_length", src_max_length)
            if max_length is None:
                max_length = src_max_length

            model_inputs = target_tokenizer(prompt_with_chat_template, return_tensors="pt", add_special_tokens=False)
            input_ids, attention_mask = verl_F.postprocess_data(
                input_ids=model_inputs["input_ids"],
                attention_mask=model_inputs["attention_mask"],
                max_length=max_length,
                pad_token_id=target_tokenizer.pad_token_id,
                left_pad=False,  # right padding
                truncation=self.config.get("truncation", "right"),
            )  # truncate from the right

            rm_input_ids.append(input_ids)
            rm_attention_mask.append(attention_mask)

        rm_input_ids = torch.cat(rm_input_ids, dim=0)
        rm_attention_mask = torch.cat(rm_attention_mask, dim=0)

        rm_position_ids = compute_position_id_with_mask(rm_attention_mask)

        rm_inputs = {"input_ids": rm_input_ids, "attention_mask": rm_attention_mask, "position_ids": rm_position_ids}

        return DataProto.from_dict(rm_inputs)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_rm_score(self, data: DataProto):
        import itertools

        from verl.utils.seqlen_balancing import get_reverse_idx, rearrange_micro_batches

        # Support all hardwares
        data = data.to(get_torch_device().current_device())
        if self._do_switch_chat_template:
            rm_data = self._switch_chat_template(data)
        else:
            rm_input_ids = data.batch["input_ids"]
            rm_attention_mask = data.batch["attention_mask"]
            rm_position_ids = data.batch["position_ids"]
            rm_inputs = {
                "input_ids": rm_input_ids,
                "attention_mask": rm_attention_mask,
                "position_ids": rm_position_ids,
            }
            rm_data = DataProto.from_dict(rm_inputs)

        # Support all hardwares
        rm_data.batch = rm_data.batch.to(get_torch_device().current_device())

        # perform forward computation
        with self.ulysses_sharding_manager:
            rm_data = self.ulysses_sharding_manager.preprocess_data(data=rm_data)
            data = self.ulysses_sharding_manager.preprocess_data(data=data)

            use_dynamic_bsz = self.config.use_dynamic_bsz
            if use_dynamic_bsz:
                max_token_len = self.config.forward_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                micro_batches, indices = rearrange_micro_batches(batch=rm_data.batch, max_token_len=max_token_len)
            else:
                micro_batches = rm_data.batch.split(self.config.micro_batch_size_per_gpu)
            output = []
            for micro_batch in micro_batches:
                rm_score = self._forward_micro_batch(micro_batch)
                output.append(rm_score)
            scores = torch.cat(output, dim=0)  # (batch_size)

            if use_dynamic_bsz:
                indices = list(itertools.chain.from_iterable(indices))
                assert len(indices) == scores.size(0), f"{len(indices)} vs. {scores.size()}"
                revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
                scores = scores[revert_indices]

            token_level_scores = self._expand_to_token_level(data, scores)
            # Note that this is only the scores, may not be the final rewards used to train RL
            output = DataProto.from_dict(tensors={"rm_scores": token_level_scores})
            output = self.ulysses_sharding_manager.postprocess_data(data=output)

        # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
        # unshard the root FSDP module
        if self.world_size > 1 and fsdp_version(self.reward_module) == 1:
            self.reward_module._handle.reshard(True)

        output = output.to("cpu")
        return output


# ================================= Async related workers =================================
class AsyncActorRolloutRefWorker(ActorRolloutRefWorker):
    def _build_rollout(self, trust_remote_code=False):
        rollout, rollout_sharding_manager = super()._build_rollout(trust_remote_code)

        # NOTE: rollout is not actually initialized here, it's deferred
        # to be initialized by AsyncvLLMServer.

        self.vllm_tp_size = self.config.rollout.tensor_model_parallel_size
        self.vllm_dp_rank = int(os.environ["RANK"]) // self.vllm_tp_size
        self.vllm_tp_rank = int(os.environ["RANK"]) % self.vllm_tp_size

        # used for sleep/wake_up
        rollout.sharding_manager = rollout_sharding_manager

        return rollout, rollout_sharding_manager

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def generate_sequences(self, prompts: DataProto):
        raise NotImplementedError("AsyncActorRolloutRefWorker does not support generate_sequences")

    @register(dispatch_mode=Dispatch.DIRECT_ROLLOUT_METHOD)
    def execute_method(self, method: Union[str, bytes], *args, **kwargs):
        """Called by ExternalRayDistributedExecutor collective_rpc."""
        if self.vllm_tp_rank == 0 and method != "execute_model":
            print(f"[DP={self.vllm_dp_rank},TP={self.vllm_tp_rank}] execute_method: {method if isinstance(method, str) else 'Callable'}")
        return self.rollout.execute_method(method, *args, **kwargs)

    @register(dispatch_mode=Dispatch.DIRECT_ROLLOUT_METHOD)
    def resume(self):
        return self.rollout.resume()

    @register(dispatch_mode=Dispatch.DIRECT_ROLLOUT_METHOD)
    def offload(self):
        return self.rollout.offload()
