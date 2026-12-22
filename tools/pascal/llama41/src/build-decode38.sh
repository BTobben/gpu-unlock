set -eu
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
PYTHONPATH="$S" python3 -c 'from attention38 import *;assert code(json.loads((s/"attplan38.json").read_text()))==(s/"attplan38.cuh").read_text()'
python3 "$S/tiles38.py"
echo '{global: _Z24ggml_cuda_flash_attn_extR25ggml_backend_cuda_contextP11ggml_tensor; local: *;};' > decode38.map
"${nvcc[@]}" -use_fast_math -DGGML_CUDA_FA -I. -I"$S" -Xcompiler -fPIC -c "$S/decode38.cu" -o dec38.o
g++-14 -shared dec38.o -Wl,--version-script=decode38.map -Wl,-z,defs -Wl,--no-as-needed "${libs[@]}" -ldl -o dec38.new
mv dec38.new decode38.so
