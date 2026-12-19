#!/usr/bin/env bash
# E112: build the Marlin launch library -> $OUT/meow_g15.so (op torch.ops.meow_g15.gemm)
# Sources: $SRC as make_g15.py wrote them. Flags follow vLLM's CMake for Marlin; sm_80 code like the wheel's Marlin
# (a 3090 runs it). Three compilers side by side at nice 10.
# usage: CUDA_HOME=<CUDA toolkit root with bin/nvcc> TORCH=<site-packages/torch> [SRC=./src] [OUT=./build] ./build.sh
#   Ours: CUDA_HOME = <venv>/lib/python3.12/site-packages/nvidia/cu13 (the CUDA 13 pip packages).
#   The cccl include below belongs to that layout; drop it for a toolkit that has no such folder.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
: "${CUDA_HOME:?set CUDA_HOME to the CUDA toolkit root (bin/nvcc, lib, include)}"
: "${TORCH:?set TORCH to the torch package folder (include/, lib/)}"
SRC=$(realpath "${SRC:-$HERE/src}"); OUT=$(realpath -m "${OUT:-$HERE/build}")
export CUDA_HOME LIBRARY_PATH="$CUDA_HOME/lib" LD_LIBRARY_PATH="$CUDA_HOME/lib" PATH="$CUDA_HOME/bin:$PATH"
export NVCC_PREPEND_FLAGS="-I$CUDA_HOME/include/cccl -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"
mkdir -p "$OUT/obj"; cd "$OUT/obj"
F=(-O3 -DNDEBUG -std=c++20 --expt-relaxed-constexpr -DENABLE_FP8 -static-global-template-stub=false -DUSE_CUDA
   -DTORCH_TARGET_VERSION=0x020B000000000000ULL -Xcompiler -fPIC,-fvisibility=hidden -gencode arch=compute_80,code=sm_80
   -DMARLIN_NAMESPACE_NAME=meowk_g15 -DMEOW_NS=meow_g15 -DMEOW_PAR_FIRST -I"$SRC" -I"$SRC/quantization/marlin" -I"$TORCH/include")
pids=()
for f in kernels_nvfp4 kernels_int4 marlin_g15_host; do nice -n 10 nvcc "${F[@]}" -c "$SRC/$f.cu" -o "$f.o" > "$f.log" 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || { tail -n 20 ./*.log; exit 1; }; done
nvcc -shared -cudart shared -o "$OUT/meow_g15.so" kernels_nvfp4.o kernels_int4.o marlin_g15_host.o -L"$TORCH/lib" \
  -ltorch -ltorch_cuda -ltorch_cpu -lc10 -Xlinker -rpath -Xlinker "$TORCH/lib:$CUDA_HOME/lib"
echo "built $OUT/meow_g15.so"
