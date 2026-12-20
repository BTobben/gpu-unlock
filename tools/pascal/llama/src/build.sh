#!/bin/bash
set -eu
S="$(cd "$(dirname "$0")" && pwd)"
: "${B:?llama-b13525 binary directory}" "${C:?CUDA runtime library directory}"
nvcc=(cuda/bin/nvcc -ccbin g++-14 -std=c++17 -arch=sm_61 -O3 -use_fast_math -extended-lambda
    -Icuda/include -Icuda/targets/x86_64-linux/include -Illama/ggml/include -Illama/ggml/src
    -Illama/ggml/src/ggml-cuda -DGGML_CUDA_USE_GRAPHS -DNDEBUG -Wno-deprecated-gpu-targets)
libs=(-L"$B" -L"$C" -Wl,-rpath-link,"$C" -Wl,-rpath-link,"$B" -lggml-cuda -lggml -lggml-base -l:libcudart.so.12 -lcuda)
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
for f in pascal dispatch optim attention;do
    if [[ ! -s "$f.o" || "$S/$f.cu" -nt "$f.o" ]];then
        "${nvcc[@]}" -c "$S/$f.cu" -o "$f.o"
    fi
    if [[ "$f" == optim && "${1:-}" == pre ]];then exit;fi
done
g++-14 -O3 -std=c++17 -Illama/include -Illama/src -Illama/ggml/include -Icuda/include -c "$S/switch.cpp" -o switch.o
if [[ ! -s kv12.o || "$S/kv12.py" -nt kv12.o ]];then bash "$S/kv12.sh";fi
core=(-Wl,-E kv12.o dispatch.o switch.o pascal.o attention.o optim.o -ldl "${libs[@]}")
g++-14 -O3 -mavx -std=c++17 -Illama/include -Illama/src -Illama/ggml/include -Illama/common -Illama/vendor -c "$S/server.cpp" -o server.o
g++-14 -o pascal-server.new server.o "${core[@]}" -lllama-server-impl -lllama-common -lllama
mv pascal-server.new pascal-server
