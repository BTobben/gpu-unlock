set -eu
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
python3 "$S/tiles42.py"
echo '{global: _Z24ggml_cuda_flash_attn_extR25ggml_backend_cuda_contextP11ggml_tensor; local: *;};' > decode42.map
"${nvcc[@]}" -use_fast_math -DGGML_CUDA_FA -I. -I"$S" -Xcompiler -fPIC -c "$S/decode42.cu" -o dec42.o
g++-14 -shared dec42.o -Wl,--version-script=decode42.map -Wl,-z,defs -Wl,--no-as-needed "${libs[@]}" -ldl -o dec42.new
mv dec42.new decode42.so
