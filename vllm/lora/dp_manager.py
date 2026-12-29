# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Literal

from vllm import envs
from vllm.config import LoRAConfig, ParallelConfig, VllmConfig
from vllm.exceptions import RetryableRequestError, VLLMServerError, VLLMValidationError
from vllm.lora.request import LoRARequest

if TYPE_CHECKING:
    from vllm.v1.engine.core_client import AsyncMPClient
    from vllm.v1.engine.output_processor import RequestState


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

    async def add_lora(self, request: LoRARequest) -> bool:
        return await self._client.add_lora_async(request)

    async def remove_lora(self, lora_id: int) -> bool:
        return await self._client.remove_lora_async(lora_id)

    async def ensure_loaded(self, request: LoRARequest | None) -> None:
        pass


class _UpdateGuard:
    """Exclude scheduling changes while a replacement uses a completed pause."""

    def __init__(self) -> None:
        self.updates = asyncio.Lock()
        self.scheduling = asyncio.Lock()
        self.resume_blocked = False

    @asynccontextmanager
    async def scheduling_change(self) -> AsyncGenerator[None, None]:
        # Wait for the writer, but allow idle updates during a long drain.
        async with self.scheduling:
            async with self.updates:
                if self.resume_blocked:
                    raise VLLMServerError(
                        "Cannot resume after a failed LoRA replacement. "
                        "Restart the engine."
                    )
            yield


class StaticDPLoRAManager(DPLoRAManager):
    """Keep adapter slots identical and resident across DP ranks."""

    def __init__(
        self,
        client: "AsyncMPClient",
        capacity: int,
        request_states: Mapping[str, "RequestState"] | None = None,
    ) -> None:
        from vllm.v1.engine.core_client import DPLBAsyncMPClient

        super().__init__(client)
        self._capacity = capacity
        self._adapters: dict[int, tuple[str, str, bool]] = {}
        self._updating_id: int | None = None
        self._guard = _UpdateGuard()
        if isinstance(client, DPLBAsyncMPClient) and request_states is not None:
            self._request_states = request_states
            self._reqs_in_flight = client.reqs_in_flight
            client._scheduling_guard = self._guard.scheduling_change
        else:
            self._request_states = None

    @staticmethod
    def _identity(request: LoRARequest) -> tuple[str, str, bool]:
        return request.lora_name, request.lora_path, request.is_3d_lora_weight

    def _check_can_update(self) -> None:
        # A leftover ID means the previous update may have left ranks out of sync.
        if self._updating_id is not None:
            raise VLLMServerError(
                "LoRA adapters may be out of sync across DP ranks. Restart the engine."
            )

    async def ensure_loaded(self, request: LoRARequest | None) -> None:
        if request is None:
            return
        if request.load_inplace:
            raise VLLMValidationError(
                "load_inplace is not supported on generation requests."
            )
        adapter_id = request.lora_int_id
        if (
            self._adapters.get(adapter_id) == self._identity(request)
            and adapter_id != self._updating_id
        ):
            return
        # A request can outlive its registration while being tokenized.
        if self._request_states is not None:
            raise VLLMValidationError(f"LoRA adapter {adapter_id} is not available.")
        await self.add_lora(request)

    async def add_lora(self, request: LoRARequest) -> bool:
        if request.load_inplace and self._request_states is None:
            raise VLLMValidationError(
                "Data-parallel load_inplace requires runtime LoRA updating "
                "on a single API server."
            )
        adapter_id = request.lora_int_id
        identity = self._identity(request)
        async with self._guard.updates:
            self._check_can_update()
            existing = self._adapters.get(adapter_id)
            if existing is not None:
                if not request.load_inplace and existing == identity:
                    return True
                if not request.load_inplace or existing[0] != request.lora_name:
                    raise VLLMValidationError(
                        f"Data-parallel LoRA adapter ID {adapter_id} is already in use."
                    )
                try:
                    self._check_idle(adapter_id)
                except (VLLMValidationError, RetryableRequestError):
                    if self._guard.scheduling.locked() or not all(
                        await self._client.call_utility_all_async("_is_keep_paused")
                    ):
                        raise
            elif len(self._adapters) >= self._capacity:
                raise VLLMValidationError(
                    "Data-parallel LoRA GPU slots are full "
                    f"(max_loras={self._capacity})."
                )
            self._updating_id = adapter_id
            # Kept requests have already passed ensure_loaded().
            self._guard.resume_blocked = existing is not None
            task = asyncio.create_task(self._client.add_lora_async(request))
            cancelled = False
            # Finish the update under the lock even if the caller disconnects.
            while not task.done():
                try:
                    await asyncio.wait([task])
                except asyncio.CancelledError:
                    cancelled = True
            try:
                if not task.result():
                    raise RuntimeError("add_lora returned False")
            except Exception as e:
                # list_loras cannot distinguish weights under the same ID.
                if existing is not None:
                    raise VLLMServerError(
                        f"Failed to replace LoRA adapter {adapter_id} on all DP ranks. "
                        "Restart the engine."
                    ) from e
                ranks = await self._client.call_utility_all_async("list_loras")
                if any(adapter_id in loras for loras in ranks):
                    raise
                self._updating_id = None
                raise VLLMValidationError(
                    f"Failed to load LoRA adapter {request.lora_name!r}: {e}"
                ) from e
            self._adapters[adapter_id] = identity
            self._updating_id = None
            self._guard.resume_blocked = False
            if cancelled:
                raise asyncio.CancelledError
            return True

    async def remove_lora(self, lora_id: int) -> bool:
        return await asyncio.shield(self._remove_lora(lora_id))

    async def _remove_lora(self, lora_id: int) -> bool:
        async with self._guard.updates:
            self._check_can_update()
            if lora_id not in self._adapters:
                raise VLLMValidationError(f"LoRA adapter {lora_id} is not loaded.")
            # No await between checking existing users and blocking new ones.
            self._check_idle(lora_id)
            self._updating_id = lora_id
            try:
                removed = await self._client.call_utility_consensus_async(
                    "remove_lora", lora_id
                )
                if removed is not True:
                    raise RuntimeError("remove_lora did not return True")
            except Exception as e:
                raise VLLMServerError(
                    f"Failed to unload LoRA adapter {lora_id} on all DP ranks. "
                    "Restart the engine."
                ) from e
            del self._adapters[lora_id]
            self._updating_id = None
            return True

    def _check_idle(self, lora_id: int) -> None:
        states = self._request_states
        if states is None:
            raise VLLMValidationError(
                "Data-parallel LoRA adapters cannot be unloaded. Restart the "
                "engine to release adapter slots."
            )
        if any(
            s.lora_request is not None and s.lora_request.lora_int_id == lora_id
            for s in states.values()
        ):
            raise VLLMValidationError(f"LoRA adapter {lora_id} is in use. Retry later.")
        # abort() drops the local state before the engine confirms completion.
        if any(rid not in states for rid in self._reqs_in_flight):
            raise RetryableRequestError("Waiting for request completion. Retry later.")


def create_dp_lora_manager(
    vllm_config: VllmConfig,
    client: "AsyncMPClient",
    request_states: Mapping[str, "RequestState"] | None = None,
) -> DPLoRAManager:
    lora_config = vllm_config.lora_config
    if (
        lora_config is not None
        and resolve_dp_lora_mode(lora_config, vllm_config.parallel_config) == "static"
    ):
        if not envs.VLLM_ALLOW_RUNTIME_LORA_UPDATING:
            request_states = None
        elif client.client_count > 1:
            raise ValueError("Runtime MoE DP LoRA requires a single API server.")
        return StaticDPLoRAManager(client, lora_config.max_loras, request_states)
    return DPLoRAManager(client)
