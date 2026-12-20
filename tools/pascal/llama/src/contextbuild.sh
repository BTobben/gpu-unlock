set -eu
g++-14 -O3 -std=c++17 -Illama/include -Illama/ggml/include -c "$S/context.cpp" -o context.o
g++-14 -o vulkan/ctx-vulkan context.o -L"$V" -Wl,-rpath-link,"$V" -lllama -lggml -lggml-base -lnvidia-ml
g++-14 -o ctx-cuda context.o -L"$B" -Wl,-rpath-link,"$B" -lllama -lggml -lggml-base -lnvidia-ml
g++-14 -o ctx-phase6 -Wl,-E context.o dispatch.o switch.o pascal.o -ldl -L"$B" -L"$C" -Wl,-rpath-link,"$C" -Wl,-rpath-link,"$B" -lggml-cuda -lggml -lggml-base -l:libcudart.so.12 -lcuda -lllama -lnvidia-ml
