set -eu
source "$S/flags.sh"
python3 "$S/tiles28.py"
"${nvcc[@]}" -use_fast_math -DGGML_CUDA_FA -I. -c "$S/micro28.cu" -o micro28.o
g++-14 micro28.o -Wl,--no-as-needed "${libs[@]}" -ldl -o micro28.new
mv micro28.new micro28
