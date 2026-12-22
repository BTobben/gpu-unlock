set -eu
source "$S/flags.sh"
python3 "$S/tiles39.py"
"${nvcc[@]}" -use_fast_math -DGGML_CUDA_FA -I. -I"$S" -c "$S/attbench39.cu" -o attbench39.o
g++-14 attbench39.o -Wl,--no-as-needed "${libs[@]}" -ldl -o attbench39.new
mv attbench39.new attbench39
