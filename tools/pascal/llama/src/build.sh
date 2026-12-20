#!/bin/bash
set -eu
S="$(cd "$(dirname "$0")" && pwd)"
: "${B:?llama-b13525 binary directory}" "${C:?CUDA runtime library directory}"
nvcc=(cuda/bin/nvcc -ccbin g++-14 -std=c++17 -arch=sm_61 -O3 -use_fast_math -extended-lambda
    -Icuda/include -Icuda/targets/x86_64-linux/include -Illama/ggml/include -Illama/ggml/src
    -Illama/ggml/src/ggml-cuda -DGGML_CUDA_USE_GRAPHS -DNDEBUG -Wno-deprecated-gpu-targets)
libs=(-L"$B" -L"$C" -Wl,-rpath-link,"$C" -Wl,-rpath-link,"$B" -lggml-cuda -lggml -lggml-base -l:libcudart.so.12 -lcuda)
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
for f in pascal dispatch attention; do
    if [[ ! -s "$f.o" || "$S/$f.cu" -nt "$f.o" || "$S/paired.cuh" -nt "$f.o" || ( "$f" == attention && ( "$S/group.cuh" -nt "$f.o" || "$S/short.cuh" -nt "$f.o" ) ) ]]; then
        if [[ "$f" == attention && "${1:-}" == pre ]];then continue;fi
        "${nvcc[@]}" -c "$S/$f.cu" -o "$f.o"
    fi
done
for f in runner context switch; do
    g++-14 -O3 -std=c++17 -Illama/include -Illama/src -Illama/ggml/include -Icuda/include -c "$S/$f.cpp" -o "$f.o"
done
if [[ "${1:-}" == pre ]];then exit;fi
core=(-Wl,-E dispatch.o switch.o pascal.o attention.o -ldl "${libs[@]}")
g++-14 -o phase7 runner.o "${core[@]}" -lllama-bench-impl -lllama
g++-14 -o ctx-phase7 context.o "${core[@]}" -lllama -lnvidia-ml
g++-14 -O3 -std=c++17 -o phase7-completion "$S/complete.cpp" "${core[@]}" -lllama-completion-impl -lllama
