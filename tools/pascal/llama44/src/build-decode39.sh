set -eu
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
PYTHONPATH="$S" python3 -c 'from attention39 import *;assert code(json.loads((s/"attplan39.json").read_text()))==(s/"attplan39.cuh").read_text()'
python3 "$S/tiles39.py"
echo '{global: _Z24ggml_cuda_flash_attn_extR25ggml_backend_cuda_contextP11ggml_tensor; local: *;};' > decode39.map
"${nvcc[@]}" -use_fast_math -DGGML_CUDA_FA -I. -I"$S" -Xcompiler -fPIC -c "$S/decode39.cu" -o dec39.o
g++-14 -shared dec39.o -Wl,--version-script=decode39.map -Wl,-z,defs -Wl,--no-as-needed "${libs[@]}" -ldl -o dec39.new
mv dec39.new decode39.so
