"""E112: our Marlin library against vLLM's op, same random NVFP4 matrices: equality and time, all SMs and fewer.

usage: MEOW_LIB=<path>/meow_g15.so python check_g15.py [sms ...]   (one card, CUDA_VISIBLE_DEVICES)"""
import os
import sys
import time

import torch

import vllm._C_stable_libtorch  # noqa: F401
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    nvfp4_marlin_process_global_scale,
    nvfp4_marlin_process_scales,
)
from vllm.scalar_type import scalar_types

torch.ops.load_library(os.environ['MEOW_LIB'])
D = torch.device('cuda')
FP4 = scalar_types.float4_e2m1f.id
ws = torch.zeros(82 * 8, dtype=torch.int, device=D)
SHAPES = {'qkv': (6656, 2304), 'gate': (6656, 2048), 'o': (2048, 6656), 'gate_up': (6656, 19968), 'down': (9984, 6656)}


def mats(K, N):
    g = torch.Generator(D).manual_seed(K * 7 + N)
    w = torch.randint(-2**31, 2**31 - 1, (K // 16, N * 2), dtype=torch.int32, device=D, generator=g)
    s, f = nvfp4_marlin_process_scales((torch.rand(K // 16, N, device=D, generator=g) + 0.5).to(torch.bfloat16), a_dtype=torch.bfloat16)
    return w, s, nvfp4_marlin_process_global_scale(torch.full((1,), 0.01 / f, device=D), torch.bfloat16)


def call(op, a, w, s, gs, extra=()):
    M, K = a.shape
    return op(a, None, w, None, s, gs, None, ws, FP4, M, w.shape[1] // 2, K, False, False, False, *extra)


up, ours = torch.ops._C.marlin_gemm, torch.ops.meow_g15.gemm
caps = [int(x) for x in sys.argv[1:]] or [78]


def ms(f, n):
    f(); torch.cuda.synchronize(); best = 9e9
    for _ in range(4):
        t = time.perf_counter()
        for _ in range(n): f()
        torch.cuda.synchronize(); best = min(best, (time.perf_counter() - t) / n * 1e3)
    return best


for M in (8, 16, 64, 2048):
    for name, (K, N) in SHAPES.items():
        w, s, gs = mats(K, N)
        a = torch.randn(M, K, device=D, dtype=torch.bfloat16, generator=torch.Generator(D).manual_seed(M))
        x, y = call(up, a, w, s, gs), call(ours, a, w, s, gs, (0, 0, 0, 0, 0))
        line = f'{name:8s} M {M:5d} equal {bool(torch.equal(x, y))} mean {x.float().abs().mean().item():.2f}'
        if M >= 2048:
            base = ms(lambda: call(up, a, w, s, gs), 6)
            line += f' | all SMs {base:.3f} ms'
            for c in caps:
                z = call(ours, a, w, s, gs, (c, 0, 0, 0, 0)); d = (z.float() - x.float()).abs().max().item() / x.float().abs().mean().item()
                line += f' | {c}: {ms(lambda: call(ours, a, w, s, gs, (c, 0, 0, 0, 0)), 6):.3f} ms, max diff {d:.1e} of mean'
        print(line, flush=True)
