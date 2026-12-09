from pathlib import Path
from datetime import datetime, timezone

import asyncio
import json
import time

import httpx

URL = "http://127.0.0.1:8000/v1/chat/completions"
MODEL = "thinkingmachines/Inkling-2-Mini"

EXPERIMENT = "001-baseline"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = Path(__file__).parent / "results"

SCHEMA_PATH = PROJECT_ROOT / "result-schema-v1.json"

async def benchmark():
    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Explain the difference between "
                    "GPU compute-bound and memory-bound "
                    "LLM inference workloads."
                ),
            }
        ],
        "temperature": 0,
        "stream": True,
        "stream_options": { "include_usage": True },
    }

    start = time.perf_counter()
    first_stream_event_time = None
    content_events = 0
    reasoning_events = 0
    usage = None
    finish_reason = None

    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0)) as client:
        async with client.stream("POST", URL, json=payload) as response:
            
            response.raise_for_status()

            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue

                data = line[6:]

                if data == "[DONE]":
                    break
                
                chunk = json.loads(data)

                if chunk.get("usage"):
                    usage = chunk["usage"]

                for choice in chunk.get("choices", []):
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

    if output_tokens and latency > 0:
        print(
            f"End-to-end output throughput: "
            f"{output_tokens / latency:.2f} tok/s"
        )
    
    if (
        output_tokens
        and output_tokens > 1
        and time_to_first_event is not None
        and latency > time_to_first_event
    ):
        print(
            f"Approx. TPOT"
            f"{(latency - time_to_first_event) * 1000 / (output_tokens - 1):.2f} ms"
        )

    result = {
        "schema_version": "1.0",
        "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "experiment": EXPERIMENT,
        "model": MODEL,
        "configuration": {
            "temperature": 0,
            "stream": True,
            "max_tokens": None,
        },
        "metrics": {
            "latency_seconds": round(latency, 4),
            "time_to_first_streamed_content_seconds": (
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
        },
        "finish_reason": finish_reason,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS_DIR / f"run-{result['run_id']}.json"

    with result_path.open("w") as f:
        json.dump(result, f, indent=2)
    
    print(f"Results saved to: {result_path}")

asyncio.run(benchmark())