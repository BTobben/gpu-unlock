#!/bin/bash
set -eu
S="$(cd "$(dirname "$0")" && pwd)"
: "${B:?llama-b13525 binary directory}" "${C:?CUDA runtime library directory}"
nvcc=(cuda/bin/nvcc -ccbin g++-14 -std=c++17 -arch=sm_61 -O3 -fmad=true -extended-lambda
    -Icuda/include -Icuda/targets/x86_64-linux/include -Illama/ggml/include -Illama/ggml/src
    -Illama/ggml/src/ggml-cuda -DGGML_CUDA_USE_GRAPHS -DNDEBUG -Wno-deprecated-gpu-targets)
libs=(-L"$B" -L"$C" -Wl,-rpath-link,"$C" -Wl,-rpath-link,"$B" -lggml-cuda -lggml -lggml-base -l:libcudart.so.12 -lcuda)
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
"${nvcc[@]}" -c "$S/matrix14.cu" -o matrix14.o
g++-14 -O3 -std=c++17 -Illama/include -Illama/src -Illama/ggml/include -Icuda/include -c "$S/switch.cpp" -o switch.o
g++-14 -O2 -std=c++17 -fPIC -shared -Illama/include -Illama/ggml/include "$S/audit.cpp" -ldl -o audit.so
if [[ "${1:-}" = pre ]];then exit;fi
bash "$S/link.sh"
"${nvcc[@]}" -c "$S/test14.cu" -o test14.o
g++-14 test14.o "${libs[@]}" -ldl -o test14
g++-14 -O3 -std=c++17 -DQ4_ONLY -Illama/include -Illama/src -Illama/ggml/include -Icuda/include -c "$S/switch.cpp" -o switch-q4.o
SWITCH_OBJECT=switch-q4.o SERVER_OUT=server14q4 bash "$S/link.sh"
