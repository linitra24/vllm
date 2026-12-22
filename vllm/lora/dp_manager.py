# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from typing import TYPE_CHECKING, Any, Literal

from vllm import envs
from vllm.config import LoRAConfig, ParallelConfig, VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.lora.request import LoRARequest

if TYPE_CHECKING:
    from vllm.v1.engine.core_client import AsyncMPClient


def resolve_dp_lora_mode(
    lora_config: LoRAConfig | None, parallel_config: ParallelConfig
) -> Literal["static"] | None:
    """Select cross-DP LoRA coordination, if needed."""
    if (
        lora_config is None
        or parallel_config.data_parallel_size == 1
        or parallel_config.is_moe_model is False
    ):
        return None
    if parallel_config.local_engines_only:
        raise ValueError(
            "Data-parallel LoRA requires internal load balancing. External/hybrid "
            "load balancing is not supported."
        )
    if envs.VLLM_ALLOW_RUNTIME_LORA_UPDATING:
        raise ValueError(
            "Data-parallel LoRA requires VLLM_ALLOW_RUNTIME_LORA_UPDATING=0. "
            "Dynamic MoE DP LoRA is not supported."
        )
    if lora_config.max_cpu_loras != lora_config.max_loras:
        raise ValueError(
            "Static data-parallel LoRA requires max_cpu_loras == max_loras."
        )
    return "static"


class DPLoRAManager:
    """Frontend coordination of LoRA registration and removal."""

    def __init__(self, client: "AsyncMPClient") -> None:
        self._client = client

    async def add_lora(self, request: LoRARequest) -> bool:
        return await self._client.add_lora_async(request)

    async def remove_lora(self, lora_id: int) -> bool:
        return await self._client.remove_lora_async(lora_id)

    async def ensure_loaded(self, request: LoRARequest | None) -> None:
        pass


class StaticDPLoRAManager(DPLoRAManager):
    """Keep adapter slots identical and resident across DP ranks."""

    def __init__(self, client: "AsyncMPClient", capacity: int) -> None:
        super().__init__(client)
        self._capacity = capacity
        self._adapters: dict[int, tuple[str, str, bool]] = {}
        self._load_failed = False
        self._incomplete_update: tuple[int, str, str, bool] | None = None
        self._lock = asyncio.Lock()

    @staticmethod
    def _identity(request: LoRARequest) -> tuple[str, str, bool]:
        return request.lora_name, request.lora_path, request.is_3d_lora_weight

    async def add_lora(self, request: LoRARequest) -> bool:
        await self.ensure_loaded(request)
        return True

    async def remove_lora(self, lora_id: int) -> bool:
        raise VLLMValidationError(
            "Data-parallel LoRA adapters cannot be unloaded. Restart the "
            "engine to release adapter slots."
        )

    async def ensure_loaded(self, request: LoRARequest | None) -> None:
        if request is None:
            return
        if request.load_inplace:
            raise VLLMValidationError(
                "Data-parallel LoRA does not support load_inplace."
            )
        adapter_id = request.lora_int_id
        identity = self._identity(request)
        if self._adapters.get(adapter_id) == identity:
            return
        # Finish loading even if the caller is cancelled so state stays accurate.
        await asyncio.shield(self._load(request, identity))

    def _check_registration(self, request: LoRARequest) -> None:
        adapter_id = request.lora_int_id
        if self._load_failed:
            raise VLLMValidationError(
                "A previous LoRA load may have left DP ranks out of sync. "
                "Restart the engine before loading another adapter."
            )
        if adapter_id in self._adapters:
            if self._adapters[adapter_id] != self._identity(request):
                raise VLLMValidationError(
                    f"Data-parallel LoRA adapter ID {adapter_id} is already in use."
                )
        elif len(self._adapters) >= self._capacity:
            raise VLLMValidationError(
                f"Data-parallel LoRA GPU slots are full (max_loras={self._capacity})."
            )

    async def _load(
        self, request: LoRARequest, identity: tuple[str, str, bool]
    ) -> None:
        adapter_id = request.lora_int_id
        async with self._lock:
            if self._adapters.get(adapter_id) == identity:
                return
            self._check_registration(request)
            if self._incomplete_update is not None:
                raise VLLMValidationError("A DP LoRA update is incomplete")
            self._load_failed = True
            try:
                if not await self._client.add_lora_async(request):
                    raise RuntimeError("add_lora returned False")
            except Exception as e:
                ranks = await self._client.call_utility_all_async("list_loras")
                if any(adapter_id in loras for loras in ranks):
                    raise
                self._load_failed = False
                raise VLLMValidationError(
                    f"Failed to load LoRA adapter {request.lora_name!r}: {e}"
                ) from e
            self._adapters[adapter_id] = identity
            self._load_failed = False

    async def update_lora(
        self, request: LoRARequest, peft_config: dict[str, Any]
    ) -> None:
        if request.load_inplace or type(request) is not LoRARequest:
            raise VLLMValidationError("Pass a plain LoRARequest without load_inplace")
        await asyncio.shield(self._update_lora(request, peft_config))

    async def _update_lora(
        self, request: LoRARequest, peft_config: dict[str, Any]
    ) -> None:
        async with self._lock:
            self._check_registration(request)
            adapter_id = request.lora_int_id
            identity = self._identity(request)
            target = (adapter_id, *identity)
            pending = self._incomplete_update
            if pending is not None and pending != target:
                raise VLLMValidationError(f"Retry LoRA {pending[0]} first")

            # Static registration is serialized and never frees a slot.
            ids = list(self._adapters)
            slot = ids.index(adapter_id) if adapter_id in ids else len(ids)
            call_all = self._client.call_utility_all_async
            # An interrupted RPC has an unknown outcome. Only an acknowledged
            # failure can be retried without restarting the engine.
            self._load_failed = True
            ready = await call_all("set_lora_update_pending", True)
            parallel = self._client.vllm_config.parallel_config
            if len(ready) != parallel.data_parallel_size:
                raise RuntimeError(
                    f"Missing DP ranks for LoRA {adapter_id} slot {slot}"
                )
            if not all(ready):
                if pending is None:
                    await call_all("set_lora_update_pending", False)
                self._load_failed = False
                raise VLLMValidationError(
                    "Call pause_generation(mode='abort', clear_cache=True) "
                    "before updating a DP LoRA"
                )
            error = await self._update_workers(
                "prepare_lora_update", adapter_id, slot, (request, peft_config)
            )
            if error:
                await call_all("collective_rpc", "abort_lora_update")
            else:
                self._incomplete_update = target
                error = await self._update_workers(
                    "commit_lora_update", adapter_id, slot, (adapter_id, slot)
                )
                if not error:
                    self._adapters[adapter_id] = identity
                    self._incomplete_update = None
            if self._incomplete_update is None:
                await call_all("set_lora_update_pending", False)
            self._load_failed = False
            if error:
                raise RuntimeError(error)

    async def _update_workers(
        self, method: str, adapter_id: int, slot: int, args: tuple
    ) -> str | None:
        results = await self._client.call_utility_all_async(
            "collective_rpc", method, None, args
        )
        parallel = self._client.vllm_config.parallel_config
        operation = f"LoRA {adapter_id} slot {slot}: {method}"
        if len(results) != parallel.data_parallel_size:
            raise RuntimeError(f"{operation}: missing DP ranks")
        errors = []
        for dp_rank, workers in enumerate(results):
            if len(workers) != parallel.world_size:
                raise RuntimeError(f"{operation}: missing workers on DP rank {dp_rank}")
            for rank, result in enumerate(workers):
                if type(result) is not int or result != slot:
                    errors.append(f"DP rank {dp_rank}, worker {rank}: {result}")
        return f"{operation} on {', '.join(errors)}" if errors else None


def create_dp_lora_manager(
    vllm_config: VllmConfig, client: "AsyncMPClient"
) -> DPLoRAManager:
    lora_config = vllm_config.lora_config
    if (
        lora_config is not None
        and resolve_dp_lora_mode(lora_config, vllm_config.parallel_config) == "static"
    ):
        return StaticDPLoRAManager(client, lora_config.max_loras)
    return DPLoRAManager(client)
