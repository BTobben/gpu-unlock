set -eu
g++-14 -O3 -mavx -std=c++17 -Illama/include -Illama/src -Illama/ggml/include -Illama/common -Illama/vendor -c "$S/server.cpp" -o server.o
g++-14 -o server16.new server.o -Wl,-E matrix15.o switch.o combined.o -ldl -L"$B" -L"$C" -Wl,-rpath-link,"$C" -Wl,-rpath-link,"$B" -lggml-cuda -lggml -lggml-base -l:libcudart.so.12 -lcuda -lllama-server-impl -lllama-common -lllama
mv server16.new server16
