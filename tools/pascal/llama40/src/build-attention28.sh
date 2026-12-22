set -eu
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
python3 "$S/tiles28.py"
echo '{global: phase27_batch; _Z24ggml_cuda_flash_attn_extR25ggml_backend_cuda_contextP11ggml_tensor; local: *;};' > attention28.map
"${nvcc[@]}" -use_fast_math -DGGML_CUDA_FA -I. -Xcompiler -fPIC -c "$S/attention28.cu" -o at28.o
g++-14 -shared at28.o -Wl,--version-script=attention28.map -Wl,-z,defs -Wl,--no-as-needed "${libs[@]}" -ldl -o at28.new
mv at28.new attention28.so
