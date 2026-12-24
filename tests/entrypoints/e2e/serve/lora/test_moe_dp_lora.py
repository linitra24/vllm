# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import shutil
from pathlib import Path

import openai
import pytest
import torch
from safetensors.torch import load_file, save_file

from tests.lora.test_olmoe_tp import MODEL_PATH, PROMPTS
from tests.utils import RemoteOpenAIServer, multi_gpu_marks
from vllm.lora.request import LoRARequest
from vllm.transformers_utils.repo_utils import hf_api
from vllm.v1.worker.gpu_worker import Worker

pytestmark = [
    *multi_gpu_marks(num_gpus=2),
    pytest.mark.skip_rust_frontend("MoE DP LoRA updates require the Python frontend"),
]


class RankLocalWorker(Worker):
    """Allow a checkpoint to be present on only one DP rank."""

    def add_lora(self, lora_request: LoRARequest) -> bool:
        path = Path(lora_request.lora_path)
        local = path / f"rank-{self.parallel_config.data_parallel_index}"
        if local.is_dir():
            lora_request.lora_path = str(local)
        return super().add_lora(lora_request)


def test_moe_dp_lora_runtime(tmp_path: Path):
    adapter = Path(hf_api().snapshot_download("vllm/olmoe-instruct-text2sql-spider"))
    policy_path = tmp_path / "policy"
    policy_path.mkdir()
    shutil.copy(adapter / "adapter_config.json", policy_path)

    filename = "adapter_model.safetensors"
    weights = load_file(str(adapter / filename))
    save_file(
        {
            name: torch.zeros_like(tensor) if ".lora_B." in name else tensor
            for name, tensor in weights.items()
        },
        str(policy_path / filename),
    )

    args = [
        "--data-parallel-size=2",
        f"--worker-cls={__name__}.RankLocalWorker",
        "--enable-expert-parallel",
        "--enable-lora",
        "--max-loras=2",
        "--lora-modules",
        f"reference={adapter}",
        "--max-model-len=1024",
        "--enforce-eager",
        "--enable-prefix-caching",
        "--enable-prompt-tokens-details",
    ]
    with RemoteOpenAIServer(
        MODEL_PATH, args, env_dict={"VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1"}
    ) as server:
        client = server.get_client().with_options(max_retries=0)

        def load(name: str, path: Path, inplace: bool = False) -> None:
            client.post(
                "load_lora_adapter",
                cast_to=str,
                body={
                    "lora_name": name,
                    "lora_path": str(path),
                    "load_inplace": inplace,
                },
            )

        def unload() -> None:
            client.post(
                "unload_lora_adapter", cast_to=str, body={"lora_name": "reference"}
            )

        def generate(name: str, *, cached: bool = False) -> str:
            outputs = []
            for rank in range(2):
                result = client.completions.create(
                    model=name,
                    prompt=PROMPTS[0],
                    temperature=0,
                    max_tokens=4,
                    extra_headers={"X-Data-Parallel-Rank": str(rank)},
                )
                details = result.usage.prompt_tokens_details
                assert (details.cached_tokens > 0) == cached
                outputs.append(result.choices[0].text)
            assert outputs[0] == outputs[1]
            return outputs[0]

        reference = generate("reference")
        load("policy", policy_path, inplace=True)
        policy = generate("policy")
        assert policy != reference
        assert generate("policy", cached=True) == policy

        with pytest.raises(openai.BadRequestError, match="already been loaded"):
            load("policy", adapter)
        with pytest.raises(openai.BadRequestError, match="slots are full"):
            load("extra", adapter)

        zero_b_path = tmp_path / "zero-b"
        policy_path.rename(zero_b_path)
        shutil.copytree(adapter, policy_path)
        load("policy", policy_path, inplace=True)
        assert generate("policy") == reference

        load("policy", zero_b_path, inplace=True)
        assert generate("policy") == policy

        partial = tmp_path / "partial"
        partial.mkdir()
        (partial / "rank-0").symlink_to(policy_path)
        with pytest.raises(openai.NotFoundError):
            load("policy", partial, inplace=True)
        with pytest.raises(openai.InternalServerError) as exc:
            generate("policy")
        assert exc.value.status_code == 503
        load("policy", policy_path, inplace=True)
        assert generate("policy") == reference

        with client.completions.create(
            model="reference",
            prompt=PROMPTS[0],
            temperature=0,
            stream=True,
            max_tokens=128,
            extra_body={"min_tokens": 128},
        ) as stream:
            next(stream)
            with pytest.raises(openai.BadRequestError, match="in use"):
                load("reference", zero_b_path, inplace=True)
            with pytest.raises(openai.BadRequestError, match="in use"):
                unload()
            assert list(stream)[-1].choices[0].finish_reason == "length"
        unload()
        with pytest.raises(openai.NotFoundError):
            generate("reference")
        load("policy", zero_b_path, inplace=True)
        load("extra", policy_path)
        assert generate("policy") == policy
        assert generate("extra") == reference
