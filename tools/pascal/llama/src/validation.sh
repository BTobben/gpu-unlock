set -eu
cuda/bin/nvcc -ccbin g++-14 -std=c++17 -arch=sm_61 -O3 -use_fast_math -extended-lambda -Icuda/include -Wno-deprecated-gpu-targets "$S/validation.cu" -Xptxas=-v -c -o validation.o
g++-14 validation.o -o validation -L"$C" -l:libcudart.so.12
