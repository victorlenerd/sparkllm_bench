
# SparkLLM Bench

A hands-on LLM inference performance engineering lab built around
the NVIDIA DGX Spark.

The project investigates the performance characteristics of
locally served large language models through repeatable experiments,
benchmarking, profiling, and optimization.

## Objectives

- Understand LLM inference performance and bottlenecks.
- Measure time to first streamed content, latency, throughput,
  and time per output token.
- Investigate GPU compute-bound and memory-bound workloads.
- Study batching, concurrency, KV-cache management, and
  speculative decoding.
- Explore CUDA and GPU kernel optimization.
- Build reproducible experiments and publish findings.

## Hardware and Software

### Hardware

- NVIDIA DGX Spark
- NVIDIA GB10 Grace Blackwell Superchip
- 128 GB unified memory

### Software

- Ubuntu Linux
- NVIDIA CUDA
- Python 3
- vLLM
- httpx

### Current inference configuration

- Model: `thinkingmachines/Inkling-2-Mini`
- Serving engine: vLLM
- API: OpenAI-compatible Chat Completions
- Endpoint: `http://127.0.0.1:8000/v1/chat/completions`

## Repository Structure

```text
sparkllm_bench/
├── experiments/
│   └── 001-baseline/
│       └── benchmark.py
├── result-schema-v1.json
├── requirements.txt
├── README.md
└── .gitignore
```

The repository will evolve as the benchmark harness,
result aggregation, and visualization components are introduced.

## Getting Started

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd sparkllm_bench
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify the inference endpoint

```bash
curl http://127.0.0.1:8000/v1/models
```

### 5. Run the baseline benchmark

```bash
python experiments/001-baseline/benchmark.py
```

## Benchmark Metrics

| Metric | Description |
|---|---|
| Latency | Total client-observed request duration |
| First streamed content | Time from request start until the first non-empty content or reasoning chunk |
| Completion tokens | Total generated tokens, including reasoning |
| Reasoning tokens | Reasoning-token subset of completion tokens |
| Output throughput | Completion tokens divided by total request latency |
| Approximate TPOT | Approximate average time per output token after first streamed content |
| Content events | Number of streamed chunks containing content |
| Reasoning events | Number of streamed chunks containing reasoning |

Note: Client-observed first streamed content is a proxy for
TTFT, not a direct measurement of model-internal token generation.

## Experiments

### 001 - Baseline Inference

**Objective:** Establish an initial performance baseline for
Inkling-2-Mini running locally through vLLM.

**Workload:**
- Single request
- Streaming enabled
- Temperature: 0
- Compute and memory-bound inference concepts

**Status:** Initial benchmark implemented.
Repeatable execution and structured result artifacts are pending.

## Results

Benchmark results and visualizations will be documented here
as the experiment harness is developed.

## Development Roadmap

1. Define a versioned benchmark result schema.
2. Capture structured results from individual benchmark runs.
3. Build a repeatable benchmark execution harness.
4. Aggregate results and calculate statistical summaries.
5. Generate performance visualizations.
6. Introduce concurrency and load testing.
7. Profile GPU execution and memory behavior.
8. Explore CUDA, Triton, and inference optimizations.

## Reproducibility

Each experiment should document:

- Model and serving-engine versions.
- Hardware and software configuration.
- Workload and generation parameters.
- Number of repetitions.
- Measurement methodology.
- Raw results and aggregated statistics.

## License

MIT License