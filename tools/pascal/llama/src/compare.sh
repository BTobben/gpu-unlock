set -eu
cuda/bin/nvcc -ccbin g++-14 -std=c++17 -arch=sm_61 -O3 -use_fast_math -extended-lambda -Icuda/include -Wno-deprecated-gpu-targets "$S/compare.cu" -Xptxas=-v -c -o compare.o
g++-14 compare.o -o compare -L"$C" -l:libcudart.so.12
