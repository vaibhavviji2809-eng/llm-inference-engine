"""Benchmark the checked-in CUDA device functions using CuPy and NVRTC."""

from pathlib import Path

import torch
import cupy as cp
import numpy as np


KERNEL_DIR = Path(__file__).resolve().parents[1] / "cuda_kernels"


def load_kernels(filename, first_launcher, names):
    source = (KERNEL_DIR / filename).read_text(encoding="utf-8")
    # NVRTC compiles device code. The launch configurations below mirror the
    # native C++ wrappers, which are exercised by the separate nvcc harnesses.
    device_source = source.split(f"\nvoid {first_launcher}(", 1)[0]
    device_source = device_source.replace("#include <cuda_runtime.h>", "")
    device_source = device_source.replace("#include <float.h>", "#define FLT_MAX 3.402823466e+38F")
    module = cp.RawModule(code=device_source, name_expressions=names)
    return tuple(module.get_function(name) for name in names)


def benchmark(run, output, expected):
    for _ in range(10):
        run()
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    start.record()
    for _ in range(100):
        run()
    stop.record()
    stop.synchronize()
    actual = cp.asnumpy(output)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
    return {
        "milliseconds": cp.cuda.get_elapsed_time(start, stop) / 100,
        "max_abs_error": float(np.max(np.abs(actual - expected))),
    }


def benchmark_torch(run, expected):
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    for _ in range(10):
        run()
    start.record()
    for _ in range(100):
        result = run()
    stop.record()
    stop.synchronize()
    actual = result.cpu().numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
    return {
        "milliseconds": start.elapsed_time(stop) / 100,
        "max_abs_error": float(np.max(np.abs(actual - expected))),
    }


def collect_cuda_report():
    rng = np.random.default_rng(0)
    size = 512
    matrix_a, matrix_b = (rng.standard_normal((size, size), dtype=np.float32) for _ in range(2))
    a, b = cp.asarray(matrix_a), cp.asarray(matrix_b)
    product = cp.empty_like(a)
    expected_product = matrix_a @ matrix_b
    matrix_shape = "512 × 512 × 512"
    matrix_args = (a, b, product, np.int32(size), np.int32(size), np.int32(size))
    names = ("matmul_naive", "matmul_tiled")
    matmul = {}
    for name, kernel in zip(names, load_kernels("matmul.cu", "launch_matmul_naive", names)):
        matmul[name] = benchmark(
            lambda: kernel((32, 32), (16, 16), matrix_args),
            product,
            expected_product,
        )
    torch_a, torch_b = (torch.from_numpy(matrix).cuda() for matrix in (matrix_a, matrix_b))
    torch_product = torch.empty_like(torch_a)
    matmul["pytorch_cuda_matmul"] = benchmark_torch(
        lambda: torch.mm(torch_a, torch_b, out=torch_product), expected_product
    )

    batch, heads, length, dim, out_dim = map(np.int32, (2, 4, 320, 16, 64))
    q, k, v = (rng.standard_normal((batch, heads, length, dim), dtype=np.float32) for _ in range(3))
    weight = rng.standard_normal((heads * dim, out_dim), dtype=np.float32)
    bias = rng.standard_normal(out_dim, dtype=np.float32)
    q_gpu, k_gpu, v_gpu, weight_gpu, bias_gpu = map(cp.asarray, (q, k, v, weight, bias))
    scores = cp.empty((batch, heads, length, length), dtype=cp.float32)
    probabilities = cp.empty_like(scores)
    attended = cp.empty_like(q_gpu)
    projected = cp.empty((batch, length, out_dim), dtype=cp.float32)
    scale = np.float32(1 / np.sqrt(dim))
    qk, softmax, av, project = load_kernels(
        "attention.cu",
        "launch_attention_pipeline",
        ("qk_matmul_kernel", "causal_softmax_kernel", "av_matmul_kernel", "output_projection_kernel"),
    )

    tokens_grid = (int(length) + 15) // 16
    batch_heads = int(batch * heads)

    def run_attention():
        qk((tokens_grid, tokens_grid, batch_heads), (16, 16),
           (q_gpu, k_gpu, scores, batch, heads, length, length, dim, scale))
        softmax((batch_heads, (int(length) + 255) // 256), (256,),
                (scores, probabilities, batch, heads, length, length))
        av((1, tokens_grid, batch_heads), (16, 16),
           (probabilities, v_gpu, attended, batch, heads, length, length, dim))
        project((4, tokens_grid, int(batch)), (16, 16),
                (attended, weight_gpu, bias_gpu, projected, batch, heads, length, dim, out_dim))

    reference = torch.nn.functional.scaled_dot_product_attention(
        torch.from_numpy(q), torch.from_numpy(k), torch.from_numpy(v), is_causal=True
    ).numpy()
    expected_projection = reference.transpose(0, 2, 1, 3).reshape(batch, length, heads * dim) @ weight + bias
    attention = benchmark(run_attention, projected, expected_projection)
    attention_shape = "2 × 4 × 320 × 16, output width 64"
    torch_q, torch_k, torch_v, torch_weight, torch_bias = (
        torch.from_numpy(array).cuda() for array in (q, k, v, weight, bias)
    )

    def run_torch_attention():
        output = torch.nn.functional.scaled_dot_product_attention(
            torch_q, torch_k, torch_v, is_causal=True
        )
        return output.transpose(1, 2).reshape(batch, length, heads * dim) @ torch_weight + torch_bias

    torch_attention = benchmark_torch(run_torch_attention, expected_projection)

    rows, cols = map(np.int32, (128, 257))
    softmax_input = rng.standard_normal((rows, cols), dtype=np.float32)
    softmax_gpu = cp.asarray(softmax_input)
    softmax_output = cp.empty_like(softmax_gpu)
    (rowwise_softmax,) = load_kernels("softmax.cu", "launch_softmax_rowwise", ("softmax_rowwise_kernel",))
    rowwise = benchmark(
        lambda: rowwise_softmax((int(rows),), (256,), (softmax_gpu, softmax_output, rows, cols)),
        softmax_output,
        torch.from_numpy(softmax_input).softmax(-1).numpy(),
    )
    return {
        "gpu": cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode(),
        "nvrtc": ".".join(map(str, cp.cuda.nvrtc.getVersion())),
        "warmup_runs": 10,
        "timed_runs": 100,
        "results": [
            {"method": name, "shape": matrix_shape, **result}
            for name, result in matmul.items()
        ] + [
            {"method": "attention_with_projection", "shape": attention_shape, **attention},
            {"method": "pytorch_cuda_attention_with_projection", "shape": attention_shape, **torch_attention},
            {"method": "rowwise_softmax", "shape": "128 × 257", **rowwise},
        ],
    }
