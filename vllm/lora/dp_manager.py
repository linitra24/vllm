# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Literal

from vllm import envs
from vllm.config import LoRAConfig, ParallelConfig, VllmConfig
from vllm.exceptions import RetryableRequestError, VLLMValidationError
from vllm.logger import init_logger
from vllm.lora.request import LoRARequest

if TYPE_CHECKING:
    from vllm.v1.engine.core_client import AsyncMPClient


logger = init_logger(__name__)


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
        self._updating = False

    async def add_lora(self, request: LoRARequest) -> bool:
        return await self._client.add_lora_async(request)

    async def remove_lora(self, lora_id: int) -> bool:
        return await self._client.remove_lora_async(lora_id)

    async def ensure_loaded(self, request: LoRARequest | None) -> None:
        pass

    def check_not_updating(self) -> None:
        if self._updating:
            raise RetryableRequestError("DP LoRA update in progress. Retry later.")


class StaticDPLoRAManager(DPLoRAManager):
    """Keep adapter slots identical and resident across DP ranks."""

    def __init__(
        self,
        client: "AsyncMPClient",
        capacity: int,
        in_use: Callable[[int, bool], bool],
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
            if lora_id not in self._adapters:
                raise VLLMValidationError(f"LoRA {lora_id} is not loaded.")
            await self._update(lora_id, None)
        return True

    async def ensure_loaded(self, request: LoRARequest | None) -> None:
        self.check_not_updating()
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
            if self._load_failed:
                raise VLLMValidationError(
                    "A previous LoRA load may have left DP ranks out of sync. "
                    "Restart the engine before loading another adapter."
                )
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
                with self._shutdown_on_error():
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

    @contextmanager
    def _shutdown_on_error(self) -> Generator[None]:
        # An unconfirmed write or resume can leave ranks out of sync.
        try:
            yield
        except (Exception, asyncio.CancelledError) as exc:
            if not envs.VLLM_ALLOW_RUNTIME_LORA_UPDATING:
                raise
            message = "DP LoRA change failed. Restart the service."
            logger.exception(message)
            self._client.shutdown()
            if isinstance(exc, asyncio.CancelledError):
                raise
            raise RuntimeError(message) from exc

    async def _update(self, adapter_id: int, request: LoRARequest | None) -> None:
        # A wait pause drains normal generation but not open input streams.
        if self._in_use(adapter_id, request is not None):
            raise VLLMValidationError(f"LoRA {adapter_id} is in use. Retry later.")

        self._updating = True
        try:
            if await self._client.is_scheduler_paused_async():
                raise VLLMValidationError("Cannot update LoRA while paused.")
            await self._pause_and_clear_caches()
            with self._shutdown_on_error():
                if request is None:
                    success = await self._client.call_utility_consensus_async(
                        "remove_lora", adapter_id
                    )
                else:
                    success = await self._client.add_lora_async(request)
                if not success:
                    raise RuntimeError(f"Failed to change LoRA {adapter_id}.")
                await self._client.resume_scheduler_async()

            if request is None:
                del self._adapters[adapter_id]
            else:
                self._adapters[adapter_id] = self._identity(request)
        finally:
            self._updating = False

    async def _pause_and_clear_caches(self) -> None:
        # DP cannot resume until all ranks have completed the pause handshake.
        pause = asyncio.create_task(
            self._client.pause_generation_async(mode="wait", clear_cache=False)
        )
        cancelled = None
        while not pause.done():
            try:
                await asyncio.wait({pause})
            except asyncio.CancelledError as exc:
                cancelled = exc
        with self._shutdown_on_error():
            pause.result()

        try:
            if cancelled is not None:
                raise cancelled
            if not await self._client.reset_prefix_cache_async(reset_connector=True):
                raise RuntimeError("Failed to clear the prefix cache.")
            await self._client.reset_encoder_cache_async()
        except BaseException:
            # No weights changed, so the old adapter is safe to serve.
            with self._shutdown_on_error():
                await self._client.resume_scheduler_async()
            raise


def create_dp_lora_manager(
    vllm_config: VllmConfig,
    client: "AsyncMPClient",
    in_use: Callable[[int, bool], bool],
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
