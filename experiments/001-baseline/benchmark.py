from pathlib import Path
from datetime import datetime, timezone

import asyncio
import json
import time
import uuid

import httpx

URL = "http://127.0.0.1:8000/v1/chat/completions"
MODEL = "thinkingmachines/Inkling-2-Mini"

EXPERIMENT = "001-baseline"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = Path(__file__).parent / "results"

SCHEMA_PATH = PROJECT_ROOT / "result-schema-v1.json"

async def benchmark(client: httpx.AsyncClient, prompt: str, max_tokens: int, workload_id: str):
    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": { "include_usage": True },
        "return_token_ids": True,
        "stream_interval": 1,
    }

    start = time.perf_counter()
    first_stream_event_time = None
    content_events = 0
    reasoning_events = 0
    usage = None
    finish_reason = None
    token_records = []

    async with client.stream("POST", URL, json=payload) as response:
        response.raise_for_status()

        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue

            received_at = time.perf_counter()

            data = line[6:]

            if data == "[DONE]":
                break
            
            chunk = json.loads(data)
        

            if chunk.get("usage"):
                usage = chunk["usage"]

            for choice in chunk.get("choices", []):
                token_ids = choice.get("token_ids", [])

                if token_ids:
                    print({
                        "received_at": received_at,
                        "token_ids": token_ids,
                        "token_count": len(token_ids)
                     })
                    token_records.append({
                        "received_at": received_at,
                        "token_ids": token_ids,
                        "token_count": len(token_ids)
                     })

                delta = choice.get("delta", {})

                content = delta.get("content") or ""
                reasoning = (
                    delta.get("reasoning_content")
                    or delta.get("reasoning")
                )

                if content:
                    if first_stream_event_time is None:
                        first_stream_event_time = time.perf_counter()
                    content_events += 1

                if reasoning:
                    if first_stream_event_time is None:
                        first_stream_event_time = time.perf_counter()
                    reasoning_events += 1

                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
        
    end = time.perf_counter()
    latency = end - start
    time_to_first_event = (
        first_stream_event_time - start
        if first_stream_event_time is not None
        else None
    )

    output_tokens = (
        usage.get("completion_tokens")
        if usage
        else None
    )

    reasoning_tokens = (
        usage.get("completion_tokens_details", {}).get("reasoning_tokens")
        if usage
        else None
    )

    output_throughput = (
        output_tokens / latency
        if output_tokens is not None and latency > 0
        else None
    )

    approx_tpot_ms = (
        (latency - time_to_first_event) * 1000 / (output_tokens - 1)
        if (
            output_tokens is not None
            and output_tokens > 1
            and time_to_first_event is not None
            and latency > time_to_first_event
        )
        else None
    )

    itl = [
        (current["received_at"] - previous["received_at"]) * 1000
        for previous, current in zip(
            token_records,
            token_records[1:]
        )
    ]

    itl_ms = sum(itl) / len(itl)

    print("\n=== Inference Baseline ===")
    print(f"Model: {MODEL}")
    print(f"Latency: {latency:.3f}s")
    print(
        f"Time to first streamed event: "
        f"{time_to_first_event:.3f}s" if time_to_first_event is not None
        else "No content streamed"
    )
    print(f"Content stream events: {content_events}")
    print(f"Reasoning stream events: {reasoning_events}")
    print(f"Completion tokens: {output_tokens}")
    print(f"Reasoning tokens: {reasoning_tokens}")
    print(f"Finish reason: {finish_reason}")

    if output_throughput is not None:
        print(
            f"End-to-end output throughput: "
            f"{output_throughput:.2f} tok/s"
        )
    
    if approx_tpot_ms is not None:
        print(
            f"Approx. TPOT"
            f"{approx_tpot_ms:.2f} ms"
        )

    if itl_ms is not None:
        print(
            "Mean Inter Chunk Latency: "
            f"{itl_ms:.2f} ms"
        )

    run_id = str(uuid.uuid4())
    run_timestamp = datetime.now(timezone.utc).isoformat()

    result = {
        "schema_version": "1.0",
        "run_id": run_id,
        "timestamp": run_timestamp,
        "experiment": EXPERIMENT,
        "workload_id": workload_id,
        "model": MODEL,
        "configuration": {
            "temperature": 0,
            "stream": True,
            "max_tokens": max_tokens,
        },
        "metrics": {
            "latency_seconds": round(latency, 4),
            "time_to_first_event_seconds": (
                round(time_to_first_event, 4) if time_to_first_event is not None else None
            ),
            "completion_tokens": output_tokens,
            "reasoning_tokens": reasoning_tokens,
            "content_events": content_events,
            "reasoning_events": reasoning_events,
            "output_throughput_tokens_per_second": (
                round(output_throughput, 2)
                if output_throughput is not None else None
            ),
            "approx_tpot_ms": (
                round(approx_tpot_ms, 2)
                if approx_tpot_ms is not None else None
            ),
            "mean_inter_chunk_latency_ms": round(itl_ms, 2),
        },
        "finish_reason": finish_reason,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS_DIR / f"run-{result['run_id']}.json"

    with result_path.open("w") as f:
        json.dump(result, f, indent=2)
    
    print(f"Results saved to: {result_path}")

    return result

async def main():
    timeout = timeout=httpx.Timeout(300.0, connect=10.0)

    async with httpx.AsyncClient(timeout=timeout) as client:
        await benchmark(
            client=client,
            prompt="Explain the difference between GPU compute-bound and memory-bound LLM inference workloads.",
            max_tokens= 128,
            workload_id="manual-test"
        )


if __name__ == "__main__":
    asyncio.run(main())