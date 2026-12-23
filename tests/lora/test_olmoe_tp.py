# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import asyncio
import os
import shutil
from collections.abc import Sequence
from itertools import count
from pathlib import Path
from typing import cast

import pytest
import torch
from safetensors.torch import load_file, save_file

import vllm
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.exceptions import VLLMValidationError
from vllm.lora.request import LoRARequest
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.worker.gpu_worker import Worker

from ..utils import multi_gpu_test

MODEL_PATH = "allenai/OLMoE-1B-7B-0125-Instruct"

PROMPT_TEMPLATE = """I want you to act as a SQL terminal in front of an example database, you need only to return the sql command to me. Do not return any additional explanation. Below is an instruction that describes a task, Write a response that appropriately completes the request.
"
##Instruction:
candidate_poll contains tables such as candidate, people. Table candidate has columns such as Candidate_ID, People_ID, Poll_Source, Date, Support_rate, Consider_rate, Oppose_rate, Unsure_rate. Candidate_ID is the primary key.
Table people has columns such as People_ID, Sex, Name, Date_of_Birth, Height, Weight. People_ID is the primary key.
The People_ID of candidate is the foreign key of People_ID of people.


###Input:
{context}

###Response:"""  # noqa: E501

EXPECTED_LORA_OUTPUT = [
    "SELECT count(*) FROM candidate",
    "SELECT count(*) FROM candidate",
    "SELECT poll_source FROM candidate GROUP BY poll_source ORDER BY count(*) DESC LIMIT 1",  # noqa: E501
    "SELECT poll_source FROM candidate GROUP BY poll_source ORDER BY count(*) DESC LIMIT 1",  # noqa: E501
]

EXPECTED_BASE_MODEL_OUTPUT = [
    "SELECT COUNT(Candidate_ID) FROM candidate",
    "SELECT COUNT(Candidate_ID) FROM candidate",
    (
        "SELECT Candidate_ID, COUNT(*) as Total_Candidates\nFROM candidate\nINNER JOIN people ON candidate.People_ID = people.People_ID",  # noqa: E501
        "SELECT Candidate_ID FROM candidate WHERE People_ID IN (SELECT People_ID FROM people)",  # noqa: E501
        "SELECT Candidate_ID FROM candidate INNER JOIN people ON candidate.People_ID = people.People_ID",  # noqa: E501
    ),
    # There are multiple acceptable responses
    (
        "SELECT Candidate_ID, Poll_Source FROM candidate WHERE People_ID IN (SELECT People_ID FROM people) ORDER BY COUNT(*) DESC LIMIT 1",  # noqa: E501
        "SELECT Candidate_ID, Poll_Source FROM candidate WHERE COUNT(People_ID) = (SELECT COUNT(People_ID) FROM people) ORDER BY Candidate_ID DESC LIMIT 1",  # noqa: E501
    ),
]


def _output_matches(generated: str, accepted: str | Sequence[str]) -> bool:
    if isinstance(accepted, str):
        accepted = (accepted,)
    return any(generated.startswith(s) for s in accepted)


PROMPTS = [
    PROMPT_TEMPLATE.format(context="How many candidates are there?"),
    PROMPT_TEMPLATE.format(context="Count the number of candidates."),
    PROMPT_TEMPLATE.format(
        context="Which poll resource provided the most number of candidate information?"  # noqa: E501
    ),
    PROMPT_TEMPLATE.format(
        context="Return the poll resource associated with the most candidates."
    ),
]


def generate_and_test(
    llm: vllm.LLM,
    lora_path: str,
    lora_id: list[int | None] | int | None,
) -> None:
    prompts = PROMPTS
    lora_request = None
    if isinstance(lora_id, int):
        lora_request = LoRARequest(str(lora_id), lora_id, lora_path)
    elif isinstance(lora_id, list):
        lora_request = [
            LoRARequest(str(i), i, lora_path) if i is not None else None
            for i in lora_id
        ]

    sampling_params = vllm.SamplingParams(temperature=0, max_tokens=64)
    outputs = llm.generate(prompts, sampling_params, lora_request=lora_request)
    # Print the outputs.
    generated_texts: list[str] = []
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text.strip()
        generated_texts.append(generated_text)
        print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")

    for i in range(len(EXPECTED_LORA_OUTPUT)):
        req_lora_id = lora_id[i] if isinstance(lora_id, list) else lora_id
        generated_text = generated_texts[i]
        expected_output = (
            EXPECTED_LORA_OUTPUT[i]
            if req_lora_id is not None
            else EXPECTED_BASE_MODEL_OUTPUT[i]
        )
        assert _output_matches(generated_text, expected_output), (
            f"Output {i}: {generated_text!r} does not match any of {expected_output!r}"
        )


def test_olmoe_lora_mixed(vllm_runner, olmoe_lora_files):
    with vllm_runner(
        MODEL_PATH,
        max_model_len=1024,
        enable_lora=True,
        max_loras=4,
        enforce_eager=True,
        hf_overrides={"head_dtype": "float32"},
        enable_chunked_prefill=True,
    ) as runner:
        generate_and_test(runner.llm, olmoe_lora_files, lora_id=[1, None, 3, None])


def test_olmoe_lora_mixed_random(vllm_runner, olmoe_lora_files, tmp_path):
    # Create a dummy LoRA with random weights based on the real one
    random_lora_path = tmp_path / "random_lora"
    shutil.copytree(olmoe_lora_files, random_lora_path)

    weights_path = random_lora_path / "adapter_model.safetensors"
    weights = load_file(str(weights_path))
    random_weights = {k: torch.randn_like(v) for k, v in weights.items()}
    save_file(random_weights, str(weights_path))

    with vllm_runner(
        MODEL_PATH,
        max_model_len=1024,
        enable_lora=True,
        max_loras=4,
        enforce_eager=True,
        enable_chunked_prefill=True,
    ) as runner:
        prompts = [
            PROMPT_TEMPLATE.format(context="How many candidates are there?"),
            PROMPT_TEMPLATE.format(context="Count the number of candidates."),
        ]

        lora_requests = [
            LoRARequest("real", 1, olmoe_lora_files),
            LoRARequest("random", 2, str(random_lora_path)),
        ]

        sampling_params = vllm.SamplingParams(temperature=0, max_tokens=64)
        outputs = runner.llm.generate(
            prompts, sampling_params, lora_request=lora_requests
        )
        assert outputs[0].outputs[0].text.strip().startswith(EXPECTED_LORA_OUTPUT[0])


@pytest.mark.parametrize("fully_sharded_loras", [False, True])
@multi_gpu_test(num_gpus=2)
def test_olmoe_lora_tp2(vllm_runner, olmoe_lora_files, fully_sharded_loras):
    with vllm_runner(
        MODEL_PATH,
        max_model_len=1024,
        enable_lora=True,
        max_loras=4,
        enforce_eager=True,
        enable_chunked_prefill=True,
        tensor_parallel_size=2,
        fully_sharded_loras=fully_sharded_loras,
    ) as runner:
        generate_and_test(runner.llm, olmoe_lora_files, lora_id=1)
        generate_and_test(runner.llm, olmoe_lora_files, lora_id=2)


async def _generate_on_rank(
    engine: AsyncLLM,
    tag: str,
    dp_rank: int,
    lora_request: LoRARequest | None,
) -> list[str]:
    async def one(i: int, prompt: str) -> str:
        final = None
        async for out in engine.generate(
            prompt,
            vllm.SamplingParams(temperature=0, max_tokens=64),
            request_id=f"{tag}-{i}",
            lora_request=lora_request,
            data_parallel_rank=dp_rank,
        ):
            final = out
        assert final is not None
        return final.outputs[0].text.strip()

    return await asyncio.gather(*(one(i, p) for i, p in enumerate(PROMPTS)))


def _check(outputs: list[str], expected: list) -> None:
    # The last prompt's greedy output varies with how EP splits the batch.
    for i, (out, exp) in enumerate(zip(outputs[:3], expected)):
        assert _output_matches(out, exp), f"Output {i}: {out!r} vs {exp!r}"


async def _run_dp2_ep(lora_path: str, ep: bool) -> None:
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            MODEL_PATH,
            max_model_len=1024,
            enable_lora=True,
            enforce_eager=True,
            hf_overrides={"head_dtype": "float32"},
            data_parallel_size=2,
            enable_expert_parallel=ep,
        )
    )
    try:
        lora = LoRARequest("1", 1, lora_path)
        # Rank 0 must apply the adapter even before it receives any requests.
        first_outputs = await _generate_on_rank(engine, "first-use", 1, lora)
        _check(first_outputs, EXPECTED_LORA_OUTPUT)

        base_outputs, lora_outputs = await asyncio.gather(
            _generate_on_rank(engine, "base", 0, None),
            _generate_on_rank(engine, "lora", 1, lora),
        )
        _check(base_outputs, EXPECTED_BASE_MODEL_OUTPUT)
        _check(lora_outputs, EXPECTED_LORA_OUTPUT)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("ep", [False, True])
@multi_gpu_test(num_gpus=2)
def test_olmoe_lora_dp2_ep(olmoe_lora_files, ep):
    """LoRA must work when the other DP rank is idle or serving base requests."""
    asyncio.run(_run_dp2_ep(olmoe_lora_files, ep))


class _ResidentLoRAUpdateWorkerExtension:
    def resident_slots(self):
        manager = cast(Worker, self).model_runner.lora_manager
        adapters = manager._adapter_manager
        assert 123 in adapters._registered_adapters.pinned_items
        assert 123 in adapters._active_adapters.pinned_items
        return adapters.lora_index_to_id

    def use_rank_local_checkpoints(self, root: str):
        # Resolve the same relative checkpoint path differently on each worker.
        rank = cast(Worker, self).parallel_config.data_parallel_index
        os.chdir(Path(root) / str(rank))

    def drop_policy_on_rank_one(self):
        worker = cast(Worker, self)
        if worker.parallel_config.data_parallel_index == 1:
            worker.remove_lora(123)


async def _run_olmoe_resident_lora_update(lora_path: str, tmp_path: Path) -> None:
    # Keep a nonzero reference adapter resident while the policy changes.
    checkpoint = Path(lora_path)
    zero_dir = tmp_path / "zero"
    zero_dir.mkdir()
    config = "adapter_config.json"
    filename = "adapter_model.safetensors"
    shutil.copyfile(checkpoint / config, zero_dir / config)
    weights = load_file(str(checkpoint / filename))
    zero = {
        k: torch.zeros_like(t) if ".lora_B." in k else t for k, t in weights.items()
    }
    save_file(zero, str(zero_dir / filename))
    policy_dir = shutil.copytree(zero_dir, tmp_path / "policy")

    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            MODEL_PATH,
            max_model_len=1024,
            enable_lora=True,
            max_loras=2,
            max_lora_rank=8,
            enforce_eager=True,
            hf_overrides={"head_dtype": "float32"},
            data_parallel_size=2,
            enable_expert_parallel=True,
            enable_prefix_caching=True,
            worker_extension_cls=f"{__name__}._ResidentLoRAUpdateWorkerExtension",
        )
    )
    policy = LoRARequest("policy", 123, str(policy_dir))
    reference = LoRARequest("reference", 124, lora_path)
    request_ids = count()

    async def generate(request: LoRARequest, rank: int):
        final = None
        async for output in engine.generate(
            PROMPTS[0],
            vllm.SamplingParams(temperature=0, max_tokens=4),
            request_id=str(next(request_ids)),
            lora_request=request,
            data_parallel_rank=rank,
        ):
            final = output
        assert final is not None
        return final.outputs[0].token_ids, final.num_cached_tokens

    async def slots():
        return await engine.engine_core.call_utility_all_async(
            "collective_rpc", "resident_slots"
        )

    def reload(path):
        return LoRARequest("policy", 123, str(path), load_inplace=True)

    try:
        assert await engine.add_lora(policy)
        assert await engine.add_lora(reference)
        assert await engine.pin_lora(123)
        assert await slots() == [[[123, 124]], [[123, 124]]]
        original, _ = await generate(policy, 0)
        baseline, _ = await generate(reference, 1)
        assert original != baseline
        with pytest.raises(VLLMValidationError, match="slots are full"):
            await engine.add_lora(LoRARequest("extra", 125, lora_path))
        with pytest.raises(VLLMValidationError, match="cannot be unloaded"):
            await engine.remove_lora(123)
        with pytest.raises(VLLMValidationError, match="Register LoRA"):
            await engine.add_lora(LoRARequest("new", 125, lora_path, load_inplace=True))
        for name, is_3d in (("new", False), ("policy", True)):
            with pytest.raises(VLLMValidationError, match="name or format"):
                await engine.add_lora(
                    LoRARequest(
                        name, 123, lora_path, load_inplace=True, is_3d_lora_weight=is_3d
                    )
                )

        with pytest.raises(VLLMValidationError, match="load_inplace"):
            await generate(reload(policy_dir), 0)
        with pytest.raises(VLLMValidationError, match="pause_generation"):
            await engine.add_lora(reload(policy_dir))
        for options in ({"mode": "keep"}, {"clear_cache": False}):
            await engine.pause_generation(**options)
            with pytest.raises(VLLMValidationError, match="pause_generation"):
                await engine.add_lora(reload(policy_dir))
            await engine.resume_generation()

        assert (await generate(policy, 0))[0] == original
        assert (await generate(policy, 0))[1] > 0
        await engine.pause_generation()
        shutil.copyfile(checkpoint / filename, policy_dir / filename)
        assert await engine.add_lora(reload(policy_dir))
        await engine.resume_generation()
        for rank in range(2):
            assert await generate(policy, rank) == (baseline, 0)
            assert (await generate(policy, rank))[1] > 0
            assert (await generate(reference, rank))[0] == baseline

        # Only rank 1 sees an incomplete checkpoint, then an oversized Q
        # projection that fails during the copy to its fixed GPU buffer.
        for rank in range(2):
            (tmp_path / str(rank)).mkdir()
        (tmp_path / "0/policy").symlink_to(zero_dir)
        broken = tmp_path / "1/policy"
        broken.mkdir()
        await engine.collective_rpc("use_rank_local_checkpoints", args=(str(tmp_path),))
        await engine.pause_generation()
        with pytest.raises(RuntimeError, match="prepare_lora_update on DP rank 1"):
            await engine.add_lora(reload("policy"))
        await engine.resume_generation()
        assert (await generate(policy, 0))[0] == baseline

        shutil.copyfile(checkpoint / config, broken / config)
        name = next(k for k in zero if "q_proj.lora_B.weight" in k)
        zero[name] = torch.cat([zero[name], zero[name][:1]])
        save_file(zero, str(broken / filename))
        await engine.pause_generation()
        with pytest.raises(RuntimeError, match="commit_lora_update on DP rank 1"):
            await engine.add_lora(reload("policy"))
        with pytest.raises(RuntimeError, match="Incomplete DP LoRA update"):
            await engine.resume_generation()
        # Utility RPCs wrap remote exceptions in a generic Exception.
        with pytest.raises(Exception, match="Cannot resume with an incomplete"):
            await engine.engine_core.resume_scheduler_async()
        with pytest.raises(VLLMValidationError, match="Retry LoRA 123"):
            await engine.add_lora(
                LoRARequest("reference", 124, lora_path, load_inplace=True)
            )
        (broken / config).unlink()
        with pytest.raises(RuntimeError, match="prepare_lora_update on DP rank 1"):
            await engine.add_lora(reload("policy"))
        with pytest.raises(RuntimeError, match="Incomplete DP LoRA update"):
            await engine.wake_up(["scheduling"])

        assert await engine.add_lora(reload(zero_dir))
        await engine.resume_generation()
        current = LoRARequest("policy", 123, str(zero_dir))
        with pytest.raises(VLLMValidationError, match="already in use"):
            await generate(policy, 0)
        for rank in range(2):
            assert (await generate(current, rank))[0] == original
            assert (await generate(reference, rank))[0] == baseline
        assert await slots() == [[[123, 124]], [[123, 124]]]

        await engine.pause_generation()
        await engine.collective_rpc("drop_policy_on_rank_one")
        with pytest.raises(RuntimeError, match="inconsistent resident LoRA"):
            await engine.add_lora(reload(zero_dir))
        with pytest.raises(RuntimeError, match="Incomplete DP LoRA update"):
            await engine.resume_generation()
    finally:
        engine.shutdown()


@multi_gpu_test(num_gpus=2)
def test_olmoe_resident_lora_update_dp2_ep(olmoe_lora_files, tmp_path, monkeypatch):
    """Reload only the policy slot, invalidate KV and recover from a partial write."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    asyncio.run(_run_olmoe_resident_lora_update(olmoe_lora_files, tmp_path))
