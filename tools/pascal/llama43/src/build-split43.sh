set -eu
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
"${nvcc[@]}" -I. -I"$S" -DGGML_CUDA_FA -Xcompiler -fPIC -c "$S/split43.cu" -o split43.o
g++-14 -shared split43.o -Wl,--no-as-needed "${libs[@]}" -ldl -o split43.so
