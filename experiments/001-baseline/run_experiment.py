import asyncio
import json

from pathlib import Path

import httpx

from benchmark import benchmark

WORKLOAD_MATRIX_PATH = Path(__file__).parent / "workload-matrix.json"
URL = "http://127.0.0.1:8000/v1/chat/completions"


async def build_prompt(
    client: httpx.AsyncClient,
    target_tokens: int,
) -> tuple[str, int]:
    base_text = (
        "Explain the architecture and performance characteristics "
        "of large language model inference, including GPU compute, "
        "memory bandwidth, attention, and KV cache managment."
    )

    prompt = base_text

    while True:
        token_count = await count_tokens(client, prompt)

        if token_count >= target_tokens:
            return prompt, token_count

        prompt += base_text

async def count_tokens(client: httpx.AsyncClient, prompt: str):
    response = await client.post(
        f"{URL.rsplit('/v1/', 1)[0]}/tokenize",
        json={
            "model": "thinkingmachines/Inkling-2-Mini",
            "prompt": prompt,
        }
    )

    response.raise_for_status()

    return response.json()["count"]


def load_workloads():
    with open(WORKLOAD_MATRIX_PATH, "r") as file:
        matrix = json.load(file)

    return matrix["workloads"]

async def main():
    async with httpx.AsyncClient(timeout=30.0) as client:
        for target in [128, 512]:
            prompt, actual_tokens = await build_prompt(client, target) 

            print(
                f"Target: {target}, "
                f"Actual: {actual_tokens}, "
                f"Characters: {len(prompt)}"
            )

if __name__ == "__main__":
    # workloads = load_workloads()

    # for workload in workloads:
    #     print(workload)

    # for target in [128, 512]:
    #     prompt = build_prompt(target)
    #     print(f"Target: {target}, Characters: {len(prompt)}")
    asyncio.run(main())