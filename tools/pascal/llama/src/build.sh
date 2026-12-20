#!/bin/bash
set -eu
S="$(cd "$(dirname "$0")" && pwd)"
: "${B:?llama-b13525 binary directory}" "${C:?CUDA runtime library directory}"
nvcc=(cuda/bin/nvcc -ccbin g++-14 -std=c++17 -arch=sm_61 -O3 -use_fast_math -extended-lambda
    -Icuda/include -Icuda/targets/x86_64-linux/include -Illama/ggml/include -Illama/ggml/src
    -Illama/ggml/src/ggml-cuda -DGGML_CUDA_USE_GRAPHS -DNDEBUG -Wno-deprecated-gpu-targets)
libs=(-L"$B" -L"$C" -Wl,-rpath-link,"$C" -Wl,-rpath-link,"$B" -lggml-cuda -lggml -lggml-base -l:libcudart.so.12 -lcuda)
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
for f in pascal attention dispatch optim;do
    if [[ ! -s "$f.o" || "$S/$f.cu" -nt "$f.o" ]];then
        "${nvcc[@]}" -c "$S/$f.cu" -o "$f.o"
    fi
    if [[ "$f" == attention && "${1:-}" == pre ]];then exit;fi
done
g++-14 -O3 -std=c++17 -Illama/include -Illama/src -Illama/ggml/include -Icuda/include -c "$S/switch.cpp" -o switch.o
core=(-Wl,-E dispatch.o switch.o pascal.o attention.o optim.o -ldl "${libs[@]}")
g++-14 -O3 -mavx -std=c++17 -Illama/include -Illama/ggml/include -c "$S/spec.cpp" -o spec.o
g++-14 -o spec9.new spec.o "${core[@]}" -lllama
mv spec9.new spec9
g++-14 -o stock9.new spec.o "${libs[@]}" -lllama
mv stock9.new stock9
g++-14 -O3 -std=c++17 -Illama/include -Illama/ggml/include "$S/index.cpp" -L"$B" -Wl,-rpath-link,"$B" -lggml -lllama -o index9
g++-14 -O3 -mavx -std=c++17 -Illama/include -Illama/ggml/include -c "$S/decoder.cpp" -o gram.o
g++-14 -o gram9.new gram.o "${core[@]}" -lllama
mv gram9.new gram9
g++-14 -o gram-stock.new gram.o "${libs[@]}" -lllama
mv gram-stock.new gram-stock
g++-14 -O3 -mavx -std=c++17 -Illama/include -Illama/ggml/include -c "$S/budget.cpp" -o budget.o
g++-14 -o budget9.new budget.o "${core[@]}" -lllama
mv budget9.new budget9
g++-14 -o budget-stock.new budget.o "${libs[@]}" -lllama
mv budget-stock.new budget-stock
g++-14 -O3 -mavx -std=c++17 -Illama/include -Illama/ggml/include -DSTEADY9 -c "$S/budget.cpp" -o steady.o
g++-14 -o steady9.new steady.o "${core[@]}" -lllama
mv steady9.new steady9
g++-14 -o steady-stock.new steady.o "${libs[@]}" -lllama
mv steady-stock.new steady-stock
