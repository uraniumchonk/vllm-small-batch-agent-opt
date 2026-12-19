#!/usr/bin/env python3
"""E112: write the sources of our own Marlin launch library for Glimmer 1.5 (op torch.ops.meow_g15.gemm).

Input: csrc/ of the vLLM checkout whose op the engine would use (here PR #71659 head 23ead69). Output: ./src beside this file.
The kernel template is upstream's, byte for byte; only the launch changes:
1. namespace marlin -> MARLIN_NAMESPACE_NAME (meowk_g15), own op namespace meow_g15;
2. five more integers at the end of the schema: sms (0 = all; a smaller number leaves SMs to a kernel on another
   stream), tk, tn, th, grid (tk 0 = upstream's choice; else this tile and thread count, on `grid` blocks, 0 = sms).
   A forced plan applies to a call that is one launch (size_m <= 64); larger calls keep upstream's plan.
Kernels: bf16 in and out with NVFP4 weights (fe2m1f, scales fe4m3fn, group 16) and with INT4 weights (u4b8, scales
bf16, groups 128 and whole column), each upstream's 15 instantiations.
Usage: python3 make_g15.py <vLLM checkout>/csrc [out folder], then build.sh
"""
import pathlib
import shutil
import sys

if len(sys.argv) < 2:
    sys.exit(__doc__)
TREE = pathlib.Path(sys.argv[1])
OUT = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path(__file__).resolve().parent / 'src'
(OUT / 'quantization/marlin').mkdir(parents=True, exist_ok=True)
(OUT / 'core').mkdir(exist_ok=True)
for f in ('dequant.h', 'kernel.h', 'marlin.cuh', 'marlin_dtypes.cuh', 'marlin_mma.h', 'marlin_template.h'):
    shutil.copy(TREE / 'quantization/marlin' / f, OUT / 'quantization/marlin' / f)
shutil.copy(TREE / 'core/scalar_type.hpp', OUT / 'core/scalar_type.hpp')
shutil.copy(TREE / 'torch_utils.h', OUT / 'torch_utils.h')
# 3. MEOW_PAR_FIRST: a launch over several 64-row batches walks (batch, column) batch first, so the SMs working at
#    the same time read the same weight tile and it comes from DRAM once instead of once per batch. Sums unchanged.
h = (OUT / 'quantization/marlin/marlin_template.h').read_text()


def hrep(old, new, count=1):
    global h
    assert h.count(old) == count, (old, h.count(old))
    h = h.replace(old, new)


hrep("""      par_id = slice_col_par / n_tiles;
      slice_col = slice_col_par % n_tiles;
""", """#ifdef MEOW_PAR_FIRST
      par_id = slice_col_par % parallel;
      slice_col = slice_col_par / parallel;
#else
      par_id = slice_col_par / n_tiles;
      slice_col = slice_col_par % n_tiles;
#endif
""")
hrep("""      slice_col = (slice_col_par + global_mn_tiles - part2_mn_tiles) % n_tiles;
      par_id = (slice_col_par + global_mn_tiles - part2_mn_tiles) / n_tiles;
""", """#ifdef MEOW_PAR_FIRST
      slice_col = (slice_col_par + global_mn_tiles - part2_mn_tiles) / parallel;
      par_id = (slice_col_par + global_mn_tiles - part2_mn_tiles) % parallel;
#else
      slice_col = (slice_col_par + global_mn_tiles - part2_mn_tiles) % n_tiles;
      par_id = (slice_col_par + global_mn_tiles - part2_mn_tiles) / n_tiles;
#endif
""")
hrep("""    if (slice_col == n_tiles) {
      A += 16 * thread_m_blocks * lda / 8;
      C += 16 * thread_m_blocks * prob_n / 8;
      slice_col = 0;
      par_id++;
    }
""", """#ifdef MEOW_PAR_FIRST
    par_id = (slice_col_par + global_mn_tiles - part2_mn_tiles) % parallel;
    slice_col = (slice_col_par + global_mn_tiles - part2_mn_tiles) / parallel;
    A = A0 + 16 * thread_m_blocks / 8 * par_id * lda;
    C = C0 + 16 * thread_m_blocks / 8 * par_id * prob_n;
#else
    if (slice_col == n_tiles) {
      A += 16 * thread_m_blocks * lda / 8;
      C += 16 * thread_m_blocks * prob_n / 8;
      slice_col = 0;
      par_id++;
    }
#endif
""")
(OUT / 'quantization/marlin/marlin_template.h').write_text(h)
t = (TREE / 'quantization/marlin/marlin.cu').read_text()


def rep(old, new, count=1):
    global t
    n = t.count(old)
    assert n == count, (old, n)
    t = t.replace(old, new)


rep('namespace marlin {', 'namespace MARLIN_NAMESPACE_NAME {')
rep('  marlin::marlin_mm(', '  MARLIN_NAMESPACE_NAME::marlin_mm(')
# the plan travels in a thread_local next to the call: marlin_mm keeps upstream's parameter list
rep('\nvoid marlin_mm(const void* A,', '''
struct meow_plan_t { int tk, tn, th, grid; };
static thread_local meow_plan_t meow_plan = {0, 0, 0, 0};

void marlin_mm(const void* A,''')
rep('    int num_threads = thread_tfg.num_threads;\n', '''    int meow_grid = 0;
    if (meow_plan.tk > 0 && prob_m <= 64 && prob_m_split == prob_m) {
      thread_config_t c{meow_plan.tk, meow_plan.tn, meow_plan.th};
      int grid = meow_plan.grid > 0 ? meow_plan.grid : sms;
      int bps = div_ceil(grid, sms);
      int smem = bps > 1 ? max_shared_mem / bps - 1024 : max_shared_mem;
      STD_TORCH_CHECK(
          prob_n % c.thread_n == 0 && prob_k % c.thread_k == 0 &&
              is_valid_config(c, thread_m_blocks, prob_m_split, prob_n, prob_k,
                              num_bits, group_size, has_zp, is_zp_float, stages,
                              smem),
          "meow_g15: plan does not fit: tk ", c.thread_k, " tn ", c.thread_n,
          " threads ", c.num_threads, " grid ", grid, " for MNK ", prob_m, " ",
          prob_n, " ", prob_k);
      thread_tfg = c;
      exec_cfg = exec_config_t{bps, c};
      meow_grid = grid;
    }
    int num_threads = thread_tfg.num_threads;
''')
rep('    int blocks = sms * exec_cfg.blocks_per_sm;\n', '''    int blocks = sms * exec_cfg.blocks_per_sm;
    if (meow_grid > 0) blocks = meow_grid;
''')
rep('    bool use_fp32_reduce, bool is_zp_float) {\n  vllm::ScalarTypeId a_type_id',
    '    bool use_fp32_reduce, bool is_zp_float, int64_t meow_sms, int64_t meow_tk,\n'
    '    int64_t meow_tn, int64_t meow_th, int64_t meow_grid) {\n  vllm::ScalarTypeId a_type_id')
rep('  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_index);\n',
    '  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_index);\n'
    '  if (meow_sms > 0 && meow_sms < sms) sms = (int)meow_sms;\n'
    '  MARLIN_NAMESPACE_NAME::meow_plan = {(int)meow_tk, (int)meow_tn, (int)meow_th,\n'
    '                                      (int)meow_grid};\n')
rep('  int min_workspace_size = sms;\n', '  int min_workspace_size = meow_grid > sms ? (int)meow_grid : sms;\n')
i = t.index('STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, m)')
j = t.index('}\n', i) + 2
assert t[i:j].count('m.impl(') == 1 and 'marlin_gemm' in t[i:j], t[i:j]
schema = ('gemm(Tensor a, Tensor? c_or_none, Tensor b_q_weight, Tensor? b_bias_or_none, Tensor b_scales, '
          'Tensor? global_scale, Tensor? b_zeros_or_none, Tensor workspace, int b_type_id, SymInt size_m, '
          'SymInt size_n, SymInt size_k, bool use_atomic_add, bool use_fp32_reduce, bool is_zp_float, int sms, '
          'int tk, int tn, int th, int grid) -> Tensor')
t = (t[:i] + '#define MEOW_LIB(ns, m) STABLE_TORCH_LIBRARY(ns, m)\n'
     '#define MEOW_LIB_IMPL(ns, k, m) STABLE_TORCH_LIBRARY_IMPL(ns, k, m)\n'
     f'MEOW_LIB(MEOW_NS, m) {{\n  m.def("{schema}");\n}}\n'
     'MEOW_LIB_IMPL(MEOW_NS, CUDA, m) { m.impl("gemm", TORCH_BOX(&marlin_gemm)); }\n' + t[j:])
(OUT / 'marlin_g15_host.cu').write_text(
    '// GENERATED by make_g15.py from upstream marlin.cu; see that script\n' + t)

THREADS = [(128, 128, 256), (64, 256, 256), (64, 128, 128), (128, 64, 128)]


def inst(b, s, groups):
    r = []
    for g in groups:
        for mb in (0.5, 1, 2, 3, 4):
            for tk, tn, th in THREADS:
                if th == 256 and (tk, tn) != ((128, 128) if mb <= 1 else (64, 256)):
                    continue
                r.append((b, s, th, max(int(mb), 1), tn // 16, tk // 16, 'true' if mb == 0.5 else 'false', g))
    return r


EXTRA = [(128, 256, 256), (64, 256, 256), (64, 128, 256), (128, 128, 256), (64, 64, 128)]  # plans upstream has no kernel for
SETS = {'nvfp4': inst('kFE2M1f', 'kFE4M3fn', [1]), 'int4': inst('kU4B8', 'kBFloat16', [-1, 8])}
have = {r[2:6] + (r[6],) for r in SETS['nvfp4']}
for mb in (0.5, 1, 2, 4):
    for tk, tn, th in EXTRA:
        r = (th, max(int(mb), 1), tn // 16, tk // 16, 'true' if mb == 0.5 else 'false')
        if r not in have: have.add(r); SETS['nvfp4'].append(('kFE2M1f', 'kFE4M3fn', *r, 1))
sel = ['// GENERATED by make_g15.py: selector, same conditions as upstream']
for name, rows in SETS.items():
    k = ['// GENERATED by make_g15.py', '#include "kernel.h"', '#include "marlin_template.h"', '',
         'namespace MARLIN_NAMESPACE_NAME {']
    for b, s, th, mb, tn, tk, m8, g in rows:
        T = (f'Marlin<vllm::kBFloat16.id(), vllm::{b}.id(), vllm::kBFloat16.id(), vllm::{s}.id(), '
             f'{th}, {mb}, {tn}, {tk}, {m8}, 4, {g}, false>')
        k.append(f'template __global__ void {T}(MARLIN_KERNEL_PARAMS);')
        sel.append(f'if (a_type == vllm::kBFloat16 && b_type == vllm::{b} && c_type == vllm::kBFloat16 && '
                   f's_type == vllm::{s} && threads == {th} && thread_m_blocks == {mb} && thread_n_blocks == {tn} '
                   f'&& thread_k_blocks == {tk} && m_block_size_8 == {m8} && stages == 4 && group_blocks == {g} && '
                   f'is_zp_float == false)\n  kernel = {T};')
    k.append('}  // namespace MARLIN_NAMESPACE_NAME')
    (OUT / f'kernels_{name}.cu').write_text('\n'.join(k) + '\n')
(OUT / 'kernel_selector.h').write_text('\n'.join(sel) + '\n')
print('wrote', OUT, {n: len(r) for n, r in SETS.items()})
