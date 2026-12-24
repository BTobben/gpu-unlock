set -eu
source "$S/flags.sh"
g++-14 -O3 -std=c++17 -Illama/include -Illama/ggml/include "$S/replay44.cpp" -L"$B" -lllama "${libs[@]}" -ldl -l:libnvidia-ml.so.1 -o replay44
