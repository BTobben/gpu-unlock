set -eu
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
d=llama/ggml/src/ggml-cuda
# Preserve the full graph's split-K count and reduction order for the suffix.
test "$(grep -c 'const int ntiles_dst   = ntiles_x' "$d/fattn-common.cuh")" = 1
sed 's/const int ntiles_dst   = ntiles_x/const int ntiles_dst   = ((124+ncols1-1)\/ncols1)/' "$d/fattn-common.cuh" > common24.cuh
sed 's/"fattn-common.cuh"/"common24.cuh"/' "$d/fattn-tile.cuh" >tile24.cuh
echo '{global: phase27_batch; _Z24ggml_cuda_flash_attn_extR25ggml_backend_cuda_contextP11ggml_tensor; local: *;};' > attention27.map
"${nvcc[@]}" -use_fast_math -DGGML_CUDA_FA -I. -Xcompiler -fPIC -c "$S/attention27.cu" -o at27.o
g++-14 -shared at27.o -Wl,--version-script=attention27.map -Wl,-z,defs -Wl,--no-as-needed "${libs[@]}" -ldl -o at27.new
mv at27.new attention27.so
