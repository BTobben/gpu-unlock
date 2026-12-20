set -eu
cuda/bin/nvcc -Lcuda/lib -Icuda/include -ccbin g++-14 -std=c++17 -arch=sm_61 -O3 -use_fast_math -Wno-deprecated-gpu-targets -Xptxas=-v "$S/micro.cu" -o micro.new
mv micro.new micro
