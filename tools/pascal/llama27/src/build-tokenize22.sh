set -eu
g++-14 -O2 -std=c++17 -Illama/include -Illama/ggml/include "$S/tokenize22.cpp" -L"$B" -Wl,-rpath-link,"$B" -lllama -lggml-base -lggml -o tokenize22
