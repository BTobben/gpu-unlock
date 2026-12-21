set -eu
python3 "$S/ops30.py"
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
python3 "$S/tiles28.py"
echo '{global: phase27_batch; _Z24ggml_cuda_flash_attn_extR25ggml_backend_cuda_contextP11ggml_tensor; local: *;};' > attention30.map
"${nvcc[@]}" -use_fast_math -DGGML_CUDA_FA -I. -I"$S" -Xcompiler -fPIC -c "attention30.cu" -o at30.o
g++-14 -shared at30.o -Wl,--version-script=attention30.map -Wl,-z,defs -Wl,--no-as-needed "${libs[@]}" -ldl -o at30.new
mv at30.new attention30.so
