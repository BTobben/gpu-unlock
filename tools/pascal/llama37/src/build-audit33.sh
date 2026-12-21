set -eu
g++-14 -O2 -std=c++17 -fPIC -shared -Illama/include -Illama/ggml/include "$S/audit33.cpp" -ldl -L"$B" -L"$C" -Wl,--no-as-needed -lggml-cuda -lggml-base -o audit33.so
