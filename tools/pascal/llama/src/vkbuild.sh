set -eu
g++-14 -O3 -std=c++17 -Illama/include -Illama/ggml/include "$S/standard.cpp" -L"$V" -Wl,-rpath-link,"$V" -lllama-bench-impl -lllama -lggml -lggml-base -o vulkan/vk-stock
