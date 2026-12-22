# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import asyncio
import json
import shutil
from collections.abc import Sequence
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

import vllm
from vllm.config import ParallelConfig
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.lora.request import LoRARequest
from vllm.v1.engine.async_llm import AsyncLLM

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
    parallel_config: ParallelConfig

    def set_lora_update_test_mode(self, mode: str):
        self._lora_update_test_mode = mode

    def get_lora_tensors(self, request: LoRARequest) -> dict[str, torch.Tensor]:
        tensors = load_file(str(Path(request.lora_path) / "adapter_model.safetensors"))
        mode = getattr(self, "_lora_update_test_mode", "real")
        if mode == "zero":
            tensors = {
                name: torch.zeros_like(tensor) if ".lora_B." in name else tensor
                for name, tensor in tensors.items()
            }
        if mode == "bad" and self.parallel_config.data_parallel_index == 1:
            # The oversized B fails when copied into the fixed GPU buffer.
            name = next(name for name in tensors if "q_proj.lora_B.weight" in name)
            tensors[name] = torch.cat([tensors[name], tensors[name][:1]])
        return tensors


async def _run_olmoe_resident_lora_update(lora_path: str) -> None:
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            MODEL_PATH,
            max_model_len=1024,
            enable_lora=True,
            max_loras=1,
            max_lora_rank=8,
            enforce_eager=True,
            hf_overrides={"head_dtype": "float32"},
            data_parallel_size=2,
            enable_expert_parallel=True,
            enable_prefix_caching=True,
            worker_extension_cls=f"{__name__}._ResidentLoRAUpdateWorkerExtension",
        )
    )
    request = LoRARequest("policy", 123, lora_path)
    peft_config = json.loads((Path(lora_path) / "adapter_config.json").read_text())

    async def generate(tag: str):
        final = None
        async for output in engine.generate(
            PROMPTS[0],
            vllm.SamplingParams(temperature=0, max_tokens=4),
            request_id=tag,
            lora_request=request,
            data_parallel_rank=0,
        ):
            final = output
        assert final is not None
        return final

    try:
        await engine.pause_generation()
        await engine.update_lora(request, peft_config)
        await engine.resume_generation()
        output_x = await generate("resident-x")
        assert (await generate("resident-x-cache")).num_cached_tokens > 0

        await engine.collective_rpc("set_lora_update_test_mode", args=("zero",))
        await engine.pause_generation()
        await engine.update_lora(request, peft_config)
        await engine.resume_generation()
        output_y = await generate("resident-y")
        assert output_y.num_cached_tokens == 0
        assert (await generate("resident-y-cache")).num_cached_tokens > 0
        assert output_x.outputs[0].token_ids != output_y.outputs[0].token_ids

        await engine.collective_rpc("set_lora_update_test_mode", args=("bad",))
        await engine.pause_generation()
        with pytest.raises(RuntimeError, match="commit_lora_update on DP rank 1"):
            await engine.update_lora(request, peft_config)
        with pytest.raises(Exception, match="incomplete DP LoRA update"):
            await engine.resume_generation()

        await engine.collective_rpc("set_lora_update_test_mode", args=("real",))
        await engine.update_lora(request, peft_config)
        await engine.resume_generation()
        assert (await generate("resident-x-retry")).outputs[0].token_ids == (
            output_x.outputs[0].token_ids
        )
    finally:
        engine.shutdown()


@multi_gpu_test(num_gpus=2)
def test_olmoe_resident_lora_update_dp2_ep(olmoe_lora_files):
    """Resident LoRA updates invalidate stale KV and fail closed across DP ranks."""
    asyncio.run(_run_olmoe_resident_lora_update(olmoe_lora_files))
