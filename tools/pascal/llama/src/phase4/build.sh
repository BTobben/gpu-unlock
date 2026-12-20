#!/bin/bash
set -eu
S="$(cd "$(dirname "$0")" && pwd)"
: "${B:?llama-b13525 binary directory}" "${C:?CUDA runtime library directory}"
nvcc=(cuda/bin/nvcc -ccbin g++-14 -std=c++17 -arch=sm_61 -O3 -use_fast_math -extended-lambda
    -Icuda/include -Icuda/targets/x86_64-linux/include -Illama/ggml/include -Illama/ggml/src
    -Illama/ggml/src/ggml-cuda -DGGML_CUDA_USE_GRAPHS -DNDEBUG -Wno-deprecated-gpu-targets)
libs=(-L"$B" -L"$C" -Wl,-rpath-link,"$C" -Wl,-rpath-link,"$B" -lggml-cuda -lggml -lggml-base -l:libcudart.so.12 -lcuda)
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
if [[ ! -f dispatch.o || "$S/dispatch.cu" -nt dispatch.o ]]; then
    "${nvcc[@]}" -c "$S/dispatch.cu" -o dispatch.o
fi
if [[ "${1:-}" == dispatch ]]; then exit; fi
"${nvcc[@]}" -c "$S/${KERNEL:-pascal.cu}" -o pascal.o
g++-14 -O3 -std=c++17 -Illama/include -Illama/ggml/include -c "$S/runner.cpp" -o runner.o
g++-14 -o experiment -Wl,-E runner.o dispatch.o pascal.o -ldl "${libs[@]}" -lllama-bench-impl -lllama
g++-14 -o reference.new runner.o "${libs[@]}" -lllama-bench-impl -lllama
mv reference.new reference
ln -sfn "$B/libggml-cuda.so" libggml-cuda.so
ln -sfn "$B/libggml-cpu-ivybridge.so" libggml-cpu-ivybridge.so
"${nvcc[@]}" -c "$S/tune.cu" -o tune.o
g++-14 -o tune tune.o pascal.o "${libs[@]}"
g++-14 -O3 -std=c++17 -o pascal-completion -Wl,-E "$S/complete.cpp" dispatch.o pascal.o -ldl "${libs[@]}" -lllama-completion-impl
"${nvcc[@]}" -c "$S/bandwidth.cu" -o bandwidth.o
g++-14 -o bandwidth bandwidth.o -L"$C" -l:libcudart.so.12
