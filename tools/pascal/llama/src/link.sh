#!/bin/bash
set -eu
g++-14 -O3 -std=c++17 -Illama/include -Illama/src -Illama/ggml/include -Icuda/include -c "$S/switch.cpp" -o switch.o
libs=(-L"$B" -L"$C" -Wl,-rpath-link,"$C" -Wl,-rpath-link,"$B" -lggml-cuda -lggml -lggml-base -l:libcudart.so.12 -lcuda)
g++-14 -o phase6 -Wl,-E runner.o dispatch.o switch.o pascal.o -ldl "${libs[@]}" -lllama-bench-impl -lllama
g++-14 -O3 -std=c++17 -o phase6-completion -Wl,-E "$S/complete.cpp" dispatch.o switch.o pascal.o -ldl "${libs[@]}" -lllama-completion-impl -lllama
