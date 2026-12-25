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


# SparkLLM Bench — LLM Performance Engineering Lab

A hands-on, engineering program focused on understanding, measuring, profiling, and optimizing Large Language Model (LLM) inference systems.

The project uses an NVIDIA DGX Spark running local vLLM workloads as its primary experimentation environment.

## Objectives

By the end of this program, you will be able to:

- Design reliable and reproducible LLM inference benchmarks.
- Understand GPU architecture, memory bandwidth, and compute utilization.
- Profile CUDA workloads and identify performance bottlenecks.
- Implement and optimize GPU kernels using NVIDIA Triton.
- Understand transformer attention and KV-cache memory management.
- Analyze LLM serving architectures, scheduling, batching, and speculative decoding.
- Build performance measurement and observability tooling.
- Publish reproducible experiments and technical findings.

---

# Milestones

## Phase 1 — Benchmarking Foundations (Days 1–14)

**Goal:** Build a reliable LLM inference benchmarking harness.

| Coding task | Expected output |
|---|---|
| Inspect local vLLM deployment | Understand serving configuration |
| Implement benchmark client | Python streaming benchmark |
| Implement performance metrics | TTFE, latency, TPOT, throughput |
| Inspect SSE responses | Streaming event inspector |
| Implement token accounting | Prompt, completion and reasoning tokens |
| Implement workload matrix | JSON workload definitions |
| Build experiment runner | `run_experiment.py` |
| Implement warmups and repeated trials | Reproducible experiments |
| Implement statistical aggregation | Mean, median, p95, standard deviation |
| Generate benchmark visualizations | Performance charts and reports |

**Primary deliverable:** A reusable Python-based LLM inference benchmarking framework.

## Phase 2 — GPU Profiling and Performance Diagnosis (Days 15–28)

**Goal:** Understand where inference time and GPU resources are spent.

| Coding task | Expected output |
|---|---|
| Build PyTorch inference workload | Repeatable profiling workload |
| Capture GPU utilization and memory | GPU telemetry collector |
| Instrument execution phases | Timing instrumentation |
| Capture CUDA profiling traces | Nsight Systems traces |
| Profile kernel execution | Nsight Compute experiments |
| Analyze memory bandwidth | Bandwidth analysis scripts |
| Compare compute-bound vs memory-bound workloads | Performance comparison report |
| Build profiling visualization | Timeline and utilization charts |

**Primary deliverable:** A GPU profiling and performance diagnosis toolkit.

## Phase 3 — Triton Kernel Engineering (Days 29–49)

**Goal:** Implement and optimize GPU kernels.

This is the major hands-on GPU programming phase.

| Coding task | Expected output |
|---|---|
| Implement vector addition | First Triton kernel |
| Optimize vector addition | Memory coalescing experiments |
| Implement reduction | Reduction kernel |
| Implement softmax | Triton softmax |
| Optimize softmax | Numerical and performance comparison |
| Implement matrix multiplication | Tiled matmul kernel |
| Optimize matrix multiplication | Tile-size experiments |
| Implement LayerNorm | Normalization kernel |
| Implement RMSNorm | RMSNorm kernel |
| Implement fused operations | Fused Triton kernel |
| Benchmark kernel variations | Kernel performance suite |

**Primary deliverable:** A collection of implemented and optimized Triton GPU kernels.

## Phase 4 — Attention and Memory Management (Days 50–63)

**Goal:** Understand the memory behavior of transformer inference.

| Coding task | Expected output |
|---|---|
| Implement attention calculations | Attention implementation |
| Explore attention memory complexity | Memory analysis |
| Build KV-cache calculator | Interactive or CLI calculator |
| Implement KV-cache allocation experiments | Cache allocation simulator |
| Experiment with cache capacity | Memory utilization measurements |
| Compare sequence lengths and batch sizes | KV-cache performance report |

**Primary deliverable:** A transformer attention and KV-cache experimentation toolkit.

## Phase 5 — LLM Serving and Scheduling (Days 64–77)

**Goal:** Understand how inference engines schedule requests and serve multiple users.

| Coding task | Expected output |
|---|---|
| Implement request scheduler simulation | Python scheduler |
| Simulate continuous batching | Batching experiment |
| Experiment with concurrency | Concurrent request benchmark |
| Compare serving configurations | Serving performance report |
| Investigate speculative decoding | Speculative decoding experiment |
| Build load generator | Go-based load generator |
| Implement request-level metrics | Metrics collection |
| Build monitoring dashboard | Serving observability dashboard |

**Primary deliverable:** An LLM serving and performance observability toolkit.

## Phase 6 — Capstone and Publication (Days 78–90)

**Goal:** Consolidate everything into a portfolio-quality engineering project.

| Coding task | Expected output |
|---|---|
| Consolidate benchmark tooling | Reusable benchmark suite |
| Run baseline experiments | Baseline dataset |
| Run optimized experiments | Optimized dataset |
| Compare baseline and optimized results | Performance analysis |
| Create debugging challenges | Practical engineering exercises |
| Package reproducible experiments | Documentation and scripts |
| Prepare course examples | Code accompanying lessons |

**Primary deliverable:** A reproducible LLM performance engineering portfolio project and accompanying technical course.

---

# Technology Stack

| Area | Technologies |
|---|---|
| Hardware | NVIDIA DGX Spark, GB10 Grace Blackwell |
| Model serving | vLLM, OpenAI-compatible API |
| Programming | Python, Go |
| GPU programming | CUDA, NVIDIA Triton |
| Deep learning | PyTorch |
| Profiling | NVIDIA Nsight Systems, Nsight Compute |
| Benchmarking | httpx, JSON Schema, custom tooling |
| Visualization | Matplotlib, performance dashboards |
| Infrastructure | Linux, Docker, NVIDIA CUDA |

# Repository Structure

The repository will progressively evolve toward the following organization:

```text
sparkllm_bench/
├── experiments/
│   ├── 001-baseline/
│   │   ├── benchmark.py
│   │   ├── run_experiment.py
│   │   ├── inspect_sse.py
│   │   ├── workload-matrix.json
│   │   └── results/
│   ├── 002-gpu-profiling/
│   ├── 003-triton-vector-add/
│   ├── 004-triton-reduction/
│   ├── 005-triton-softmax/
│   └── ...
├── kernels/
│   ├── vector_add/
│   ├── reduction/
│   ├── softmax/
│   ├── matmul/
│   ├── layernorm/
│   └── rmsnorm/
├── profiling/
├── serving/
├── loadgen/
├── analysis/
├── docs/
├── quizzes/
├── reports/
├── requirements.txt
└── README.md
```

This is the intended destination structure; directories will be introduced as the corresponding phases begin.

# Final Outcome

The objective is to have built a collection of practical engineering artifacts demonstrating the ability to:

1. Measure LLM inference performance accurately.
2. Diagnose GPU performance bottlenecks.
3. Implement and optimize GPU kernels.
4. Understand transformer inference memory requirements.
5. Engineer high-performance LLM serving systems.
6. Evaluate and communicate performance improvements using reproducible experiments.

The emphasis is on **building, measuring, profiling, optimizing, and explaining real systems**, rather than simply studying LLM performance theory.


## License

MIT License