set -eu
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
python3 "$S/tiles32.py"
echo '{global: _Z24ggml_cuda_flash_attn_extR25ggml_backend_cuda_contextP11ggml_tensor; local: *;};' > decode32.map
"${nvcc[@]}" -use_fast_math -DGGML_CUDA_FA -I. -I"$S" -Xcompiler -fPIC -c "$S/decode32.cu" -o dec32.o
g++-14 -shared dec32.o -Wl,--version-script=decode32.map -Wl,-z,defs -Wl,--no-as-needed "${libs[@]}" -ldl -o dec32.new
mv dec32.new decode32.so
