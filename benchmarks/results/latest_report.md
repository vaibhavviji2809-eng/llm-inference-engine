# Benchmark Report

Generated automatically for the current local environment.

## Environment

- Python: `3.12.16`
- PyTorch: `2.11.0+cu128`
- CUDA available: `True`
- Model and Python benchmark device: `cpu`
- Platform: `Windows-11-10.0.26300-SP0`

## KV Cache

| Method | Seconds | Tokens/sec |
| --- | ---: | ---: |
| full_recompute | 0.007779 | 2056.69 |
| kv_cache | 0.007872 | 2032.64 |

## Batching

| Method | Seconds | Tokens/sec |
| --- | ---: | ---: |
| serial_kv_cache | 0.032451 | 1972.22 |
| batched_kv_cache | 0.045782 | 1397.92 |

Batching metadata:

- prompts: `4`
- avg batch size: `1.00`
- max batch size: `1`
- cache rebuilds: `34`
- speedup vs serial: `0.71x`

## Quantization

| Type | Memory (MiB) | Seconds | Tokens/sec | Loss | Loss Delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 0.2656 | 0.007807 | 2049.48 | 0.2030 | 0.0000 |
| FP16 | 0.1328 | 0.012319 | 1298.85 | 0.2030 | -0.0000 |
| INT8 | 0.0709 | 0.008906 | 1796.57 | 0.2023 | -0.0007 |

## Attention

| Method | Milliseconds | Tokens/sec | Estimated Memory (bytes) |
| --- | ---: | ---: | ---: |
| naive_attention | 0.2304 | 555627.90 | 131072 |
| flash_attention | 0.3712 | 344827.59 | 65536 |

## CUDA Kernels

NVIDIA GeForce RTX 5070 Laptop GPU, NVRTC 12.8. Mean GPU event time across 100 runs
after 10 warmup runs. Inputs and outputs stayed on the GPU during timing.
All results passed numerical comparisons with CPU NumPy or PyTorch references.

| Method | Shape | Milliseconds | Max absolute error |
| --- | --- | ---: | ---: |
| matmul_naive | 512 × 512 × 512 | 0.1996 | 9.92e-05 |
| matmul_tiled | 512 × 512 × 512 | 0.1443 | 9.92e-05 |
| pytorch_cuda_matmul | 512 × 512 × 512 | 0.0315 | 6.1e-05 |
| attention_with_projection | 2 × 4 × 320 × 16, output width 64 | 0.3015 | 3.81e-06 |
| pytorch_cuda_attention_with_projection | 2 × 4 × 320 × 16, output width 64 | 0.0560 | 6.68e-06 |
| rowwise_softmax | 128 × 257 | 0.0070 | 9.31e-09 |

## Notes

- KV cache and batching are measured on the current tiny checkpoint.
- Batched decoding now uses per-request KV cache state grouped by matching cache lengths.
