set -eu
g++-14 -O3 -std=c++17 -Illama/include -Illama/ggml/include "$S/index.cpp" -L"$B" -Wl,-rpath-link,"$B" -lggml -lllama -o index10
