set -eu
source "$S/flags.sh"
python3 "$S/tiles42.py"
"${nvcc[@]}" -use_fast_math -DGGML_CUDA_FA -I. -I"$S" -c "$S/attbench42.cu" -o attbench42.o
g++-14 attbench42.o -Wl,--no-as-needed "${libs[@]}" -ldl -o attbench42.new
mv attbench42.new attbench42
