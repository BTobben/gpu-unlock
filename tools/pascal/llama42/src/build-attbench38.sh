set -eu
source "$S/flags.sh"
python3 "$S/tiles38.py"
"${nvcc[@]}" -use_fast_math -DGGML_CUDA_FA -I. -I"$S" -c "$S/attbench38.cu" -o attbench38.o
g++-14 attbench38.o -Wl,--no-as-needed "${libs[@]}" -ldl -o attbench38.new
mv attbench38.new attbench38
