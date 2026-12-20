#!/bin/bash
set -eu
export S="$(cd "$(dirname "$0")" && pwd)"
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
"${nvcc[@]}" -c "$S/matrix15.cu" -o matrix15.o
g++-14 -O3 -std=c++17 -Illama/include -Illama/src -Illama/ggml/include -Icuda/include -c "$S/switch.cpp" -o switch.o
"${nvcc[@]}" -use_fast_math -c "$S/attention17.cu" -o joint.o
"${nvcc[@]}" -c "$S/replay19.cu" -o replay19.o
if [[ "${1:-}" = pre ]];then exit;fi
bash "$S/link.sh"
