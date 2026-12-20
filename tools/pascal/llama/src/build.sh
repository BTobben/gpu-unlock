#!/bin/bash
set -eu
export S="$(cd "$(dirname "$0")" && pwd)"
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
if [[ "${1:-}" != att ]];then
    "${nvcc[@]}" -c "$S/matrix15.cu" -o matrix15.o
    g++-14 -O3 -std=c++17 -DQ4_ONLY -Illama/include -Illama/src -Illama/ggml/include -Icuda/include -c "$S/switch.cpp" -o switch.o
    "${nvcc[@]}" -c "$S/test15.cu" -o test15.o
    g++-14 test15.o "${libs[@]}" -ldl -o test15
fi
g++-14 -O3 -c "$S/noatt.cpp" -o noatt.o
ATT_OBJECT=noatt.o SERVER_OUT=server-shared bash "$S/link.sh"
if [[ "${1:-}" = pre ]];then exit;fi
"${nvcc[@]}" -use_fast_math -DSINGLE_PROFILE -c "$S/attention15.cu" -o attention15.o
bash "$S/link.sh"
"${nvcc[@]}" -use_fast_math -c "$S/attention15.cu" -o combined.o
ATT_OBJECT=combined.o SERVER_OUT=server-combined bash "$S/link.sh"
