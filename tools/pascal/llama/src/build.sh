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
for f in runner switch;do
    g++-14 -O3 -std=c++17 -Illama/include -Illama/src -Illama/ggml/include -Icuda/include -c "$S/$f.cpp" -o "$f.o"
done
core=(-Wl,-E dispatch.o switch.o pascal.o attention.o optim.o -ldl "${libs[@]}")
g++-14 -o phase8.new runner.o "${core[@]}" -lllama-bench-impl -lllama
mv phase8.new phase8
g++-14 -O3 -std=c++17 -o phase8-completion -Wl,-E "$S/complete.cpp" "${core[@]}" -lllama-completion-impl -lllama
if test -f "$S/spec.cpp";then
    g++-14 -O3 -std=c++17 -Illama/include -Illama/ggml/include -c "$S/spec.cpp" -o spec.o
    g++-14 -o spec8.new spec.o "${core[@]}" -lllama
    mv spec8.new spec8
    g++-14 -o spec-stock spec.o "${libs[@]}" -lllama
fi
if test ! -s old.o;then "${nvcc[@]}" -I"$S" -c "$S/phase7/dispatch.cu" -o old.o;fi
if test ! -s att7.o;then "${nvcc[@]}" -I"$S" -c "$S/phase7/attention.cu" -o att7.o;fi
g++-14 -O3 -std=c++17 -Illama/include -Illama/src -Illama/ggml/include -Icuda/include -c "$S/phase7/switch.cpp" -o oldswitch.o
if test -f "$S/spec.cpp";then
    g++-14 -o spec7 -Wl,-E spec.o old.o oldswitch.o pascal.o att7.o -ldl "${libs[@]}" -lllama
fi
