# CUDA-Accelerated Transformer Inference Engine From Scratch

An end-to-end systems project for learning and demonstrating how modern LLM inference stacks are built under the hood.

This repository is focused on implementing the core pieces ourselves:

- a decoder-only transformer built from low-level matrix operations
- KV-cached incremental decoding
- quantization experiments across FP32, FP16, and INT8
- handwritten CUDA kernels for matrix multiplication
- a FastAPI inference server and benchmark surface
- cache-aware batching metrics with speedup and batch-size reporting

The goal is not just to get a model to generate text. The goal is to understand and expose the engineering layers that matter to real inference systems: kernels, memory movement, caching, batching, precision tradeoffs, and serving architecture.

## Why This Project

This is the kind of project that maps well to:

- AI infrastructure roles
- inference and systems engineering internships
- research engineering applications
- systems-focused graduate programs

If someone opens the repo, they should be able to see both implementation depth and a clear roadmap toward production-style inference features.

## Current Status

Implemented now:

- Phase 1: decoder-only transformer from scratch
- Phase 2: naive and tiled CUDA matmul kernels plus benchmark harness
- Phase 3: KV cache with incremental decoding and throughput benchmark
- Phase 4: FP32, FP16, and INT8 comparison utilities
- Phase 5: first-pass continuous batching benchmark and API surface
- Phase 7A: numerically stable CUDA softmax kernel
- Phase 7B: CUDA attention pipeline kernel
- Phase 8: NaiveAttention and FlashAttention implementations
- Phase 9: paged KV cache abstractions
- Phase 10: attention and CUDA benchmark surfaces
- Phase 11: dashboard metrics for tokens/sec, VRAM, batch size, latency, and cache hits
- Inference server: FastAPI endpoints for generation, streaming, chat, batching, model info, benchmarking, and dashboard metrics
- Reporting layer: auto-generated JSON and Markdown benchmark summaries with batching metadata

Latest additions:

- numerically stable CUDA softmax and attention kernels with output projection
- `NaiveAttention` and `FlashAttention` comparison helpers
- paged KV cache abstractions with reuse, eviction, and fragmentation metrics
- attention benchmark entry point plus CUDA benchmark harness
- dashboard metrics for cache hits and VRAM visibility

The benchmark report includes measured CUDA kernel timings and PyTorch GPU baselines
from an RTX 5070 Laptop GPU. The bundled checkpoint, CLI generation, and FastAPI
inference run on CPU. The CUDA benchmark harness runs the handwritten kernels on GPU.

## Benchmark Results

Mean GPU time over 100 measured runs after 10 warmup runs on an RTX 5070 Laptop GPU
with NVRTC 12.8. All outputs passed numerical checks against NumPy or PyTorch CPU
references.

| Workload | Implementation | Mean time |
| --- | --- | ---: |
| FP32 matmul, 512 × 512 × 512 | Naive CUDA | 0.1996 ms |
| FP32 matmul, 512 × 512 × 512 | Tiled CUDA | 0.1443 ms |
| FP32 matmul, 512 × 512 × 512 | PyTorch CUDA | 0.0315 ms |
| Causal attention with output projection, 320 tokens | Handwritten CUDA | 0.3015 ms |
| Causal attention with output projection, 320 tokens | PyTorch CUDA | 0.0560 ms |
| Row-wise softmax, 128 × 257 | Handwritten CUDA | 0.0070 ms |

The tiled kernel was 1.38× as fast as the naive kernel at this matrix size.
The [full report](benchmarks/results/latest_report.md) includes workload shapes,
numerical errors, CPU decoding results, and batching metrics. [Raw JSON](benchmarks/results/latest_report.json)

## What's Inside

```text
llm-inference-engine/
|- transformer/
|- tokenizer/
|- cuda_kernels/
|- quantization/
|- kv_cache/
|- batching/
|- server/
|- dashboard/
|- benchmarks/
|- docs/
`- research/
```

High-signal folders:

- [transformer](transformer): from-scratch decoder model, attention, LayerNorm, feed-forward blocks
- [kv_cache](kv_cache): cache objects and incremental decode support
- [quantization](quantization): FP16 and INT8 conversion helpers
- [cuda_kernels](cuda_kernels): handwritten CUDA kernels
- [server/app](server/app): inference runtime and API surface
- [benchmarks](benchmarks): benchmark harnesses and result templates

## Implemented Features

### Transformer

- token embeddings
- positional embeddings
- multi-head self-attention
- manual softmax
- LayerNorm
- feed-forward network
- transformer blocks
- full decoder-only architecture

Implementation constraints:

- no PyTorch transformer APIs
- weights stored as `torch.nn.Parameter`
- linear layers built with `torch.matmul`
- attention projections are explicit in code

### KV Cache

- per-layer key/value cache storage
- incremental decode path
- cache vs full-recompute benchmark

The latest CPU run measured 2,057 tokens/sec with full recomputation and 2,033
tokens/sec with the KV cache, using 16 generated tokens per request.

### Quantization

- FP32 baseline
- FP16 model copy
- INT8 weight-only quantization

In the latest CPU run, INT8 weight-only quantization reduced estimated model
storage from 0.2656 MiB (FP32) to 0.0709 MiB. FP16 used 0.1328 MiB.

### Server

- `GET /health`
- `GET /model`
- `GET /metrics/summary`
- `GET /dashboard`
- `POST /generate`
- `POST /stream`
- `POST /chat`
- `POST /benchmark`
- `POST /batch_generate`
- `POST /benchmark_batching`

### Reporting

- consolidated JSON benchmark export
- consolidated Markdown benchmark report
- benchmark artifacts written under `benchmarks/results/`
- latest local benchmark snapshot: [latest_report.md](benchmarks/results/latest_report.md)

## Quick Start

Install Python dependencies:

```bash
py -m pip install -r requirements.txt
```

Run greedy inference with the bundled checkpoint:

```powershell
py scripts/generate.py --prompt Hello --sample-tokens 20 --temperature 0.0
```

Expected output from the bundled checkpoint:

```text
Hello how are you.
Hello
```

To train a fresh demo checkpoint:

```powershell
py scripts/train_tiny_transformer.py --steps 250 --prompt Hello
```

Benchmark KV cache:

```bash
py scripts/benchmark_kv_cache.py --prompt Hello --sample-tokens 32 --repeats 20
```

Benchmark quantization:

```bash
py scripts/benchmark_quantization.py --prompt Hello --sample-tokens 24 --repeats 10
```

Benchmark attention:

```bash
py scripts/benchmark_attention.py
```

Benchmark batching:

```bash
py scripts/benchmark_batching.py --sample-tokens 16 --repeats 5
```

Generate a consolidated benchmark report:

```bash
py scripts/generate_benchmark_report.py
```

To include the handwritten CUDA kernels and PyTorch GPU baselines, use a
CUDA-enabled PyTorch build and install CuPy with headers matching your CUDA
version. For CUDA 12:

```powershell
py -m pip install "cupy-cuda12x[ctk]"
py -m scripts.generate_benchmark_report --cuda-kernels
```

See the [benchmark setup](benchmarks/README.md#gpu-results-with-nvrtc) for
Windows header configuration and the native `nvcc` harnesses.

Run the FastAPI server:

```bash
py -m uvicorn server.app.main:app --reload
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d "{\"prompt\":\"Hello\",\"max_new_tokens\":16,\"temperature\":0.0,\"use_kv_cache\":true}"
```

## Limitations Right Now

- the toy tokenizer only supports characters seen in [data/tiny_corpus.txt](data/tiny_corpus.txt)
- the current checkpoint is intentionally tiny and is meant for architecture experimentation, not model quality
- the repository is otherwise phase-complete for the current scope

## Roadmap

The near-term roadmap is in [docs/roadmap.md](docs/roadmap.md).

The current benchmark scope covers the handwritten kernels and equivalent PyTorch GPU
operations. Full-stack TensorRT and vLLM comparisons are follow-up experiments.

## Documentation

- [Architecture Notes](docs/architecture.md)
- [Roadmap](docs/roadmap.md)
- [Blog Draft: Building a Transformer From Scratch](docs/blog/part1_transformer_from_scratch.md)
