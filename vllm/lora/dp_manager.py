# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from vllm import envs
from vllm.config import LoRAConfig, ParallelConfig, VllmConfig
from vllm.exceptions import RetryableRequestError, VLLMValidationError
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
    if lora_config.max_cpu_loras != lora_config.max_loras:
        raise ValueError(
            "Static data-parallel LoRA requires max_cpu_loras == max_loras."
        )
    return "static"


@dataclass
class _PendingUpdate:
    adapter_id: int
    phase: Literal["preparing", "writing", "resuming"] = "preparing"
    target: tuple[str, str, bool] | None = None


class DPLoRAManager:
    """Frontend coordination of LoRA registration and removal."""

    def __init__(self, client: "AsyncMPClient") -> None:
        self._client = client
        self._pending_update: _PendingUpdate | None = None

    async def add_lora(self, request: LoRARequest) -> bool:
        return await self._client.add_lora_async(request)

    async def remove_lora(self, lora_id: int) -> bool:
        return await self._client.remove_lora_async(lora_id)

    async def ensure_loaded(self, request: LoRARequest | None) -> None:
        pass

    def check_no_pending_update(self, retry_id: int | None = None) -> None:
        if self._pending_update and self._pending_update.adapter_id != retry_id:
            raise VLLMValidationError(
                "Incomplete DP LoRA update. Retry LoRA "
                f"{self._pending_update.adapter_id} before resuming generation."
            )


class StaticDPLoRAManager(DPLoRAManager):
    """Keep adapter slots identical and resident across DP ranks."""

    def __init__(
        self, client: "AsyncMPClient", capacity: int, in_use: Callable[[int], bool]
    ) -> None:
        super().__init__(client)
        self._capacity = capacity
        self._in_use = in_use
        self._adapters: dict[int, tuple[str, str, bool]] = {}
        self._load_failed = False
        self._lock = asyncio.Lock()

    @staticmethod
    def _identity(request: LoRARequest) -> tuple[str, str, bool]:
        return request.lora_name, request.lora_path, request.is_3d_lora_weight

    def _check_change(self, retry_id: int | None) -> None:
        self.check_no_pending_update(retry_id)
        if self._load_failed:
            raise VLLMValidationError(
                "A previous LoRA load may have left DP ranks out of sync. "
                "Restart the engine before changing adapters."
            )

    async def add_lora(self, request: LoRARequest) -> bool:
        if envs.VLLM_ALLOW_RUNTIME_LORA_UPDATING:
            await self._load(request)
        else:
            await self.ensure_loaded(request)
        return True

    async def remove_lora(self, lora_id: int) -> bool:
        if not envs.VLLM_ALLOW_RUNTIME_LORA_UPDATING:
            raise VLLMValidationError("Static data-parallel LoRAs cannot be unloaded.")
        async with self._lock:
            self._check_change(lora_id)
            if lora_id not in self._adapters:
                raise VLLMValidationError(f"LoRA {lora_id} is not loaded.")
            await self._update(lora_id, None)
        return True

    async def ensure_loaded(self, request: LoRARequest | None) -> None:
        if self._pending_update:
            raise RetryableRequestError("DP LoRA update in progress. Retry later.")
        if request is None:
            return
        if request.load_inplace:
            raise VLLMValidationError(
                "Use load_inplace only with add_lora and "
                "VLLM_ALLOW_RUNTIME_LORA_UPDATING=1."
            )
        if self._adapters.get(request.lora_int_id) == self._identity(request):
            return
        # A request that was still being tokenized must not reload an old ID.
        if envs.VLLM_ALLOW_RUNTIME_LORA_UPDATING:
            raise VLLMValidationError(f"LoRA {request.lora_name!r} is not loaded.")
        await asyncio.shield(self._load(request))

    async def _load(self, request: LoRARequest) -> None:
        adapter_id = request.lora_int_id
        identity = self._identity(request)
        async with self._lock:
            self._check_change(adapter_id if request.load_inplace else None)
            current = self._adapters.get(adapter_id)
            if current is not None:
                if current == identity and not request.load_inplace:
                    return
                if not request.load_inplace or current[0] != request.lora_name:
                    raise VLLMValidationError(
                        f"Data-parallel LoRA adapter ID {adapter_id} is already in use."
                    )
                await self._update(adapter_id, request)
                return
            if len(self._adapters) >= self._capacity:
                raise VLLMValidationError(
                    "Data-parallel LoRA GPU slots are full "
                    f"(max_loras={self._capacity})."
                )
            self._load_failed = True
            try:
                if not await self._client.add_lora_async(request):
                    raise RuntimeError("add_lora returned False")
            except (Exception, asyncio.CancelledError) as e:
                if envs.VLLM_ALLOW_RUNTIME_LORA_UPDATING:
                    await self._client.remove_lora_async(adapter_id)
                ranks = await self._client.call_utility_all_async("list_loras")
                if any(adapter_id in loras for loras in ranks):
                    raise
                self._load_failed = False
                if isinstance(e, asyncio.CancelledError):
                    raise
                raise VLLMValidationError(
                    f"Failed to load LoRA adapter {request.lora_name!r}: {e}"
                ) from e
            self._adapters[adapter_id] = identity
            self._load_failed = False

    async def _pause(self) -> None:
        # DP cannot resume until every rank has finished the pause handshake.
        pause = asyncio.create_task(
            self._client.pause_generation_async(mode="wait", clear_cache=False)
        )
        cancelled = False
        while not pause.done():
            try:
                await asyncio.wait([pause])
            except asyncio.CancelledError:
                cancelled = True
        pause.result()
        if cancelled:
            raise asyncio.CancelledError

    async def _prepare_update(self, adapter_id: int) -> _PendingUpdate:
        if self._pending_update:
            # A previous rollback could not confirm the resume.
            await self._client.resume_scheduler_async()
        self._pending_update = pending = _PendingUpdate(adapter_id)
        try:
            if await self._client.is_scheduler_paused_async():
                raise VLLMValidationError("Cannot update LoRA while paused.")
        except BaseException:
            self._pending_update = None
            raise
        try:
            await self._pause()
            if not await self._client.reset_prefix_cache_async(reset_connector=True):
                raise RuntimeError("Failed to clear the prefix cache.")
            await self._client.reset_encoder_cache_async()
        except BaseException:
            # No weights changed, so the old adapter is safe to serve.
            await self._client.resume_scheduler_async()
            self._pending_update = None
            raise
        pending.phase = "writing"
        return pending

    async def _update(self, adapter_id: int, request: LoRARequest | None) -> None:
        # A wait pause leaves queued requests and open input streams in place.
        if self._in_use(adapter_id):
            raise VLLMValidationError(f"LoRA {adapter_id} is in use. Retry later.")
        target = self._identity(request) if request else None
        pending = self._pending_update
        if pending is None or pending.phase == "preparing":
            pending = await self._prepare_update(adapter_id)

        # After a partial write only a full retry is safe. After a successful
        # write, retry just the resume, even for a same-path replacement.
        if pending.phase == "writing":
            if request is None:
                await self._client.remove_lora_async(adapter_id)
                ranks = await self._client.call_utility_all_async("list_loras")
                if any(adapter_id in loras for loras in ranks):
                    raise RuntimeError(
                        f"Failed to unload LoRA {adapter_id} on all ranks."
                    )
            elif not await self._client.add_lora_async(request):
                raise RuntimeError("add_lora returned False")
            pending.target = target
            pending.phase = "resuming"
        elif pending.target != target:
            raise VLLMValidationError("Retry the completed LoRA operation to resume.")

        await self._client.resume_scheduler_async()
        if target is None:
            del self._adapters[adapter_id]
        else:
            self._adapters[adapter_id] = target
        self._pending_update = None


def create_dp_lora_manager(
    vllm_config: VllmConfig,
    client: "AsyncMPClient",
    in_use: Callable[[int], bool],
) -> DPLoRAManager:
    lora_config = vllm_config.lora_config
    if (
        lora_config is not None
        and resolve_dp_lora_mode(lora_config, vllm_config.parallel_config) == "static"
    ):
        if envs.VLLM_ALLOW_RUNTIME_LORA_UPDATING and client.client_count > 1:
            raise ValueError("Runtime DP LoRA requires a single API server.")
        return StaticDPLoRAManager(client, lora_config.max_loras, in_use)
    return DPLoRAManager(client)
