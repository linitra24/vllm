# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from copy import copy
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import msgspec

from vllm import envs
from vllm.config import LoRAConfig, ParallelConfig, VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.lora.request import LoRARequest

if TYPE_CHECKING:
    from vllm.v1.engine.core_client import AsyncMPClient


class LoRAPrepareResult(NamedTuple):
    target: tuple[int, str, str, bool]
    slot: int | None
    error: str | None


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
        self._pending_reload: int | None = None

    def check_no_pending_update(self) -> None:
        # Also guard the intervals when only some cores have set/cleared their flag.
        if self._pending_reload is not None:
            raise RuntimeError(f"Incomplete DP LoRA update for {self._pending_reload}")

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
        self._lock = asyncio.Lock()

    @staticmethod
    def _identity(request: LoRARequest) -> tuple[str, str, bool]:
        return request.lora_name, request.lora_path, request.is_3d_lora_weight

    async def add_lora(self, request: LoRARequest) -> bool:
        if request.load_inplace:
            if type(request) is not LoRARequest:
                raise VLLMValidationError("DP reload requires a plain LoRARequest")
            reload_task = asyncio.create_task(self._reload(copy(request)))
            try:
                await asyncio.shield(reload_task)
            except asyncio.CancelledError:
                # The caller must not see cancellation while workers are writing.
                await asyncio.shield(reload_task)
                raise
        else:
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
                "Use add_lora for load_inplace instead of an inference request."
            )
        self.check_no_pending_update()
        adapter_id = request.lora_int_id
        identity = self._identity(request)
        if self._adapters.get(adapter_id) == identity:
            return
        # Finish loading even if the caller is cancelled so state stays accurate.
        await asyncio.shield(self._load(request, identity))

    async def _load(
        self, request: LoRARequest, identity: tuple[str, str, bool]
    ) -> None:
        adapter_id = request.lora_int_id
        async with self._lock:
            self.check_no_pending_update()
            if adapter_id in self._adapters:
                if self._adapters[adapter_id] != identity:
                    raise VLLMValidationError(
                        f"Data-parallel LoRA adapter ID {adapter_id} is already in use."
                    )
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

    def _check_reload(self, request: LoRARequest) -> None:
        adapter_id = request.lora_int_id
        if self._load_failed:
            raise RuntimeError("DP ranks may be out of sync. Restart the engine.")
        if self._pending_reload not in (None, adapter_id):
            raise VLLMValidationError(f"Retry LoRA {self._pending_reload} first")
        old = self._adapters.get(adapter_id)
        if old is None:
            raise VLLMValidationError(f"Register LoRA {adapter_id} before reloading")
        name, path, is_3d = self._identity(request)
        if name != old[0] or is_3d != old[2]:
            raise VLLMValidationError(f"Cannot change LoRA {adapter_id} name or format")
        if any(
            other != adapter_id and identity[:2] == (name, path)
            for other, identity in self._adapters.items()
        ):
            raise VLLMValidationError(
                f"LoRA {adapter_id} would share a prefix cache key"
            )
        size = self._client.vllm_config.parallel_config.data_parallel_size
        if self._client.get_engine_ranks() != list(range(size)):
            raise VLLMValidationError(f"LoRA {adapter_id} reload requires all DP ranks")

    async def _reload(self, request: LoRARequest) -> None:
        async with self._lock:
            self._check_reload(request)
            adapter_id = request.lora_int_id
            retry = self._pending_reload is not None
            self._pending_reload = adapter_id
            ready = await self._set_pending(True)
            if not all(ready):
                if not retry:
                    await self._set_pending(False)
                self._load_failed = False
                raise VLLMValidationError(
                    f"LoRA {adapter_id} blocked by DP rank {ready.index(False)}. "
                    "Call pause_generation(mode='abort', clear_cache=True) first."
                )

            slot, error = await self._prepare(request)
            if error:
                if not retry:
                    await self._set_pending(False)
            else:
                error = await self._commit(adapter_id, slot)
            self._load_failed = False
            if error:
                raise RuntimeError(error)

            self._adapters[adapter_id] = self._identity(request)
            await self._set_pending(False)

    async def _set_pending(self, pending: bool) -> list[bool]:
        # An interrupted broadcast leaves the ranks in an unknown state.
        self._load_failed = True
        failure = f"LoRA {self._pending_reload} pause guard failed. Restart the engine."
        try:
            results = await self._client.call_utility_all_async(
                "set_lora_update_pending", pending
            )
        except Exception as exc:
            raise RuntimeError(failure) from exc
        size = self._client.vllm_config.parallel_config.data_parallel_size
        if (
            len(results) != size
            or any(type(ok) is not bool for ok in results)
            or (not pending and not all(results))
        ):
            raise RuntimeError(failure)
        if not pending:
            self._pending_reload = None
            self._load_failed = False
        return results

    async def _prepare(self, request: LoRARequest) -> tuple[int, str | None]:
        target = (request.lora_int_id, *self._identity(request))
        slot = None
        error = None
        prepared = False
        try:
            results = await self._workers("prepare_lora_update", request)
            for worker, result in results:
                try:
                    reply = msgspec.convert(result, type=LoRAPrepareResult)
                except msgspec.ValidationError as exc:
                    raise RuntimeError(
                        f"{worker}: invalid prepare reply. Restart the engine."
                    ) from exc
                index = reply.slot
                if (
                    reply.target != target
                    or index is None
                    or not 0 <= index < self._capacity
                    or (slot is not None and slot != index)
                ):
                    raise RuntimeError(
                        f"{worker}, slot {index}: inconsistent resident LoRA "
                        f"{reply.target} ({reply.error}). Restart the engine."
                    )
                slot = index
                if reply.error:
                    error = f"{worker}, slot {slot}: {reply.error}"
            assert slot is not None
            prepared = error is None
            return slot, error
        finally:
            if not prepared:
                for worker, ok in await self._workers("abort_lora_update"):
                    if ok is not True:
                        raise RuntimeError(f"{worker} failed. Restart the engine.")

    async def _commit(self, adapter_id: int, slot: int) -> str | None:
        results = await self._workers("commit_lora_update", adapter_id, slot)
        errors = []
        for worker, result in results:
            if isinstance(result, str):
                errors.append(f"{worker}, slot {slot}: {result}")
            elif type(result) is not int or result != slot:
                raise RuntimeError(
                    f"{worker}, slot {slot}: bad reply {result}. Restart the engine."
                )
        return ", ".join(errors) or None

    async def _workers(self, method: str, *args: Any) -> list[tuple[str, Any]]:
        parallel = self._client.vllm_config.parallel_config
        operation = f"LoRA {self._pending_reload} {method}"
        try:
            results = await self._client.call_utility_all_async(
                "collective_rpc", method, None, args
            )
        except Exception as exc:
            raise RuntimeError(f"{operation}: {exc}. Restart the engine.") from exc
        if len(results) != parallel.data_parallel_size:
            raise RuntimeError(f"{operation}: missing DP ranks. Restart the engine.")
        replies = []
        for dp_rank, workers in enumerate(results):
            where = f"{operation} on DP rank {dp_rank}"
            if not workers or len(workers) != parallel.world_size:
                raise RuntimeError(f"{where}: missing workers. Restart the engine.")
            for rank, result in enumerate(workers):
                replies.append((f"{where}, worker {rank}", result))
        return replies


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
