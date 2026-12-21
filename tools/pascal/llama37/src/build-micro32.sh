set -eu
source "$S/flags.sh"
python3 "$S/tiles32.py"
"${nvcc[@]}" -use_fast_math -DGGML_CUDA_FA -I. -I"$S" -c "$S/micro32.cu" -o micro32.o
g++-14 micro32.o -Wl,--no-as-needed "${libs[@]}" -ldl -o micro32.new
mv micro32.new micro32
