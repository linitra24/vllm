# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from typing import TYPE_CHECKING, Literal

from vllm import envs
from vllm.config import LoRAConfig, ParallelConfig, VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.lora.request import LoRARequest

if TYPE_CHECKING:
    from vllm.v1.engine.core_client import AsyncMPClient
    from vllm.v1.engine.output_processor import OutputProcessor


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
    if lora_config.max_cpu_loras != lora_config.max_loras:
        raise ValueError(
            "Static data-parallel LoRA requires max_cpu_loras == max_loras."
        )
    return "static"


class DPLoRAManager:
    """Frontend coordination of LoRA registration and removal."""

    def __init__(self, client: "AsyncMPClient") -> None:
        self._client = client
        self._pending_update: int | None = None

    async def add_lora(self, request: LoRARequest) -> bool:
        return await self._client.add_lora_async(request)

    async def remove_lora(self, lora_id: int) -> bool:
        return await self._client.remove_lora_async(lora_id)

    async def ensure_loaded(self, request: LoRARequest | None) -> None:
        pass

    def check_no_pending_update(self, retry_id: int | None = None) -> None:
        if self._pending_update is not None and self._pending_update != retry_id:
            raise VLLMValidationError(
                f"Incomplete DP LoRA update. Retry LoRA {self._pending_update} "
                "before resuming generation."
            )


class StaticDPLoRAManager(DPLoRAManager):
    """Keep adapter slots identical and resident across DP ranks."""

    def __init__(
        self,
        client: "AsyncMPClient",
        capacity: int,
        output_processor: "OutputProcessor",
    ) -> None:
        super().__init__(client)
        self._capacity = capacity
        self._output_processor = output_processor
        self._adapters: dict[int, tuple[str, str, bool]] = {}
        self._load_failed = False
        self._lock = asyncio.Lock()

    @staticmethod
    def _identity(request: LoRARequest) -> tuple[str, str, bool]:
        return request.lora_name, request.lora_path, request.is_3d_lora_weight

    async def add_lora(self, request: LoRARequest) -> bool:
        if request.load_inplace and not envs.VLLM_ALLOW_RUNTIME_LORA_UPDATING:
            raise VLLMValidationError(
                "DP load_inplace requires VLLM_ALLOW_RUNTIME_LORA_UPDATING=1."
            )
        # Finish the operation even if the caller is cancelled.
        await asyncio.shield(self._change(request.lora_int_id, request))
        return True

    async def remove_lora(self, lora_id: int) -> bool:
        if not envs.VLLM_ALLOW_RUNTIME_LORA_UPDATING:
            raise VLLMValidationError("Static data-parallel LoRAs cannot be unloaded.")
        await asyncio.shield(self._change(lora_id, None))
        return True

    async def ensure_loaded(self, request: LoRARequest | None) -> None:
        if request is None:
            return
        if request.load_inplace:
            raise VLLMValidationError(
                "Use add_lora for load_inplace, then generate with load_inplace=False."
            )
        if self._adapters.get(request.lora_int_id) == self._identity(request):
            return
        # A request that was still being tokenized must not reload an old ID.
        if envs.VLLM_ALLOW_RUNTIME_LORA_UPDATING:
            raise VLLMValidationError(f"LoRA {request.lora_name!r} is not loaded.")
        await self.add_lora(request)

    async def _change(self, adapter_id: int, request: LoRARequest | None) -> None:
        async with self._lock:
            can_retry = request is None or request.load_inplace
            self.check_no_pending_update(adapter_id if can_retry else None)
            current = self._adapters.get(adapter_id)
            if current is not None and request is not None:
                if not request.load_inplace and current == self._identity(request):
                    return
                if not request.load_inplace or current[0] != request.lora_name:
                    raise VLLMValidationError(
                        f"Data-parallel LoRA adapter ID {adapter_id} is already in use."
                    )
            if self._load_failed:
                raise VLLMValidationError(
                    "A previous LoRA load may have left DP ranks out of sync. "
                    "Restart the engine before loading another adapter."
                )
            if current is not None:
                await self._update(adapter_id, request)
                return
            if request is None:
                raise VLLMValidationError(f"LoRA {adapter_id} is not loaded.")
            if len(self._adapters) >= self._capacity:
                raise VLLMValidationError(
                    "Data-parallel LoRA GPU slots are full "
                    f"(max_loras={self._capacity})."
                )
            self._load_failed = True
            try:
                if not await self._client.add_lora_async(request):
                    raise RuntimeError("add_lora returned False")
            except Exception as e:
                if envs.VLLM_ALLOW_RUNTIME_LORA_UPDATING:
                    await self._client.remove_lora_async(adapter_id)
                ranks = await self._client.call_utility_all_async("list_loras")
                if any(adapter_id in loras for loras in ranks):
                    raise
                self._load_failed = False
                raise VLLMValidationError(
                    f"Failed to load LoRA adapter {request.lora_name!r}: {e}"
                ) from e
            self._adapters[adapter_id] = self._identity(request)
            self._load_failed = False

    async def _update(self, adapter_id: int, request: LoRARequest | None) -> None:
        if self._pending_update is None:
            self._pending_update = adapter_id
            try:
                if await self._client.is_scheduler_paused_async():
                    raise VLLMValidationError("Cannot update LoRA while paused.")
                await self._client.pause_generation_async(
                    mode="wait", clear_cache=False
                )
            except Exception:
                self._pending_update = None
                raise

        # Clear weight-dependent caches only, keeping the frontend and engine
        # multimodal processor caches in sync.
        if not await self._client.reset_prefix_cache_async(reset_connector=True):
            raise RuntimeError("Failed to clear the prefix cache.")
        await self._client.reset_encoder_cache_async()

        # A failed write may have replaced only some shards. Keep all ranks
        # paused until a full retry of this adapter succeeds.
        if request is None:
            # A wait pause drains running requests but leaves queued ones intact.
            queued = [
                rid
                for rid, state in self._output_processor.request_states.items()
                if state.lora_request and state.lora_request.lora_int_id == adapter_id
            ]
            if queued:
                aborted = self._output_processor.abort_requests(queued, internal=True)
                await self._client.abort_requests_async(aborted)
            await self._client.remove_lora_async(adapter_id)
            # A retry may find the adapter already absent on some ranks.
            ranks = await self._client.call_utility_all_async("list_loras")
            if any(adapter_id in loras for loras in ranks):
                raise RuntimeError(f"Failed to unload LoRA {adapter_id} on all ranks.")
            del self._adapters[adapter_id]
        else:
            if not await self._client.add_lora_async(request):
                raise RuntimeError("add_lora returned False")
            self._adapters[adapter_id] = self._identity(request)
        try:
            await self._client.resume_scheduler_async()
        finally:
            self._pending_update = None


def create_dp_lora_manager(
    vllm_config: VllmConfig,
    client: "AsyncMPClient",
    output_processor: "OutputProcessor",
) -> DPLoRAManager:
    lora_config = vllm_config.lora_config
    if (
        lora_config is not None
        and resolve_dp_lora_mode(lora_config, vllm_config.parallel_config) == "static"
    ):
        if envs.VLLM_ALLOW_RUNTIME_LORA_UPDATING and client.client_count > 1:
            raise ValueError("Runtime DP LoRA requires a single API server.")
        return StaticDPLoRAManager(client, lora_config.max_loras, output_processor)
    return DPLoRAManager(client)
