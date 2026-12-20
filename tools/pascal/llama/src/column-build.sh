set -eu
cuda/bin/nvcc -ccbin g++-14 -std=c++17 -arch=sm_61 -O3 -use_fast_math -extended-lambda \
  -Icuda/include -Icuda/targets/x86_64-linux/include -Illama/ggml/include -Illama/ggml/src \
  -Illama/ggml/src/ggml-cuda -DGGML_CUDA_USE_GRAPHS -DNDEBUG -Wno-deprecated-gpu-targets \
  -c "$S/column-test.cu" -o column-test.o
g++-14 column-test.o -o column-test -L"$C" -l:libcudart.so.12
