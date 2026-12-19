"""E112: launch plans for few rows: every instantiated tile shape and several block counts per matrix, against upstream's choice.

Each case is a CUDA graph over COPIES different matrices (no L2 reuse between calls). The table it prints names the fastest plans; plans.json holds our picks for 82 SMs as [most rows, tk, tn, threads, blocks].
usage: python sweep_small.py <path>/meow_g15.so <rows,rows> [out.json] [name:KxN,name:KxN]"""
import json
import statistics
import sys

import torch

import vllm._C_stable_libtorch  # noqa: F401
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    nvfp4_marlin_process_global_scale,
    nvfp4_marlin_process_scales,
)
from vllm.scalar_type import scalar_types

D = torch.device('cuda'); FP4 = scalar_types.float4_e2m1f.id; LIB, ROWS = sys.argv[1], [int(x) for x in sys.argv[2].split(',')]
torch.ops.load_library(LIB); op = torch.ops.meow_g15.gemm; ws = torch.zeros(82 * 8, dtype=torch.int, device=D)
SH = {'qkv': (6656, 2304), 'draft_qkv': (6656, 3072), 'gate': (6656, 2048), 'o': (2048, 6656), 'gate_up': (6656, 19968), 'down': (9984, 6656)}
if len(sys.argv) > 4: SH = {x.split(':')[0]: tuple(int(y) for y in x.split(':')[1].split('x')) for x in sys.argv[4].split(',')}
CFG = [(128, 128, 256), (64, 256, 256), (64, 128, 128), (128, 64, 128), (128, 256, 256), (64, 128, 256), (64, 64, 128)]
COPIES = 6 if sum(k * n for k, n in SH.values()) < 1.5e9 else 3; pool = torch.cuda.graph_pool_handle(); out = {}


def mats(K, N, i):
    g = torch.Generator(D).manual_seed(K * 7 + N + i)
    w = torch.randint(-2**31, 2**31 - 1, (K // 16, N * 2), dtype=torch.int32, device=D, generator=g)
    s, f = nvfp4_marlin_process_scales((torch.rand(K // 16, N, device=D, generator=g) + 0.5).to(torch.bfloat16), a_dtype=torch.bfloat16)
    return w, s, nvfp4_marlin_process_global_scale(torch.full((1,), 0.01 / f, device=D), torch.bfloat16)


def graph(W, a, K, N, plan):
    M = a.shape[0]; f = lambda: [op(a, None, w, None, s, gs, None, ws, FP4, M, N, K, False, False, False, 0, *plan) for w, s, gs in W]
    f(); g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=pool): r = f()
    return g, r


def time_all(gs, rounds=7):
    t = {k: [] for k in gs}; e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(rounds):
        for k, (g, _) in gs.items():
            e0.record()
            for _ in range(6): g.replay()
            e1.record(); e1.synchronize(); t[k].append(e0.elapsed_time(e1) / 6 / COPIES * 1e3)
    return {k: statistics.median(v) for k, v in t.items()}


for name, (K, N) in SH.items():
    W = [mats(K, N, i) for i in range(COPIES)]
    ideal = (K * N * 0.5 + K // 16 * N) / 887e9 * 1e6
    for M in ROWS:
        a = torch.randn(M, K, device=D, dtype=torch.bfloat16); gs = {'up': graph(W, a, K, N, (0, 0, 0, 0))}; bad = set(); one = lambda plan: op(a, None, W[0][0], None, W[0][1], W[0][2], None, ws, FP4, M, N, K, False, False, False, 0, *plan).float(); ref = one((0, 0, 0, 0)); worst = 0.0
        for tk, tn, th in CFG:
            if N % tn or K % tk: continue
            nt, kt = N // tn, K // tk; grids = {82, nt, 2 * nt, 3 * nt, 4 * nt, 78, 80, 123, 164}
            for g in sorted(x for x in grids if 36 <= x <= 328):
                try: d = ((one((tk, tn, th, g)) - ref).abs().max() / ref.abs().mean()).item()
                except RuntimeError: continue
                if not d < 0.1: bad.add(f'{tk},{tn},{th}'); continue
                worst = max(worst, d); gs[f'{tk},{tn},{th},{g}'] = graph(W, a, K, N, (tk, tn, th, g))
        t = time_all(gs); best = sorted(t, key=t.get)[:4]; out[f'{K}:{N}:{M}'] = t
        print(f"{name:8s} M {M:3d} read floor {ideal:5.1f} | upstream {t['up']:6.2f} us | " + ' | '.join(f'{b} {t[b]:.2f}' for b in best) + f' | max diff {worst:.1e} of mean, {len(gs)} plans, wrong sums: {sorted(bad)}', flush=True)
        del gs
    del W
if len(sys.argv) > 3 and sys.argv[3] != '-': json.dump(out, open(sys.argv[3], 'w'), indent=0)
