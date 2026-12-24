set -eu
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
python3 "$S/mmq41.py"
echo '{global: _Z19ggml_cuda_mul_mat_qR*; local: *;};' >mmq41.map
name=mmq41;extra=()
if [[ ${1:-} == tune ]];then name=tune41;extra=(-DTUNE41);fi
"${nvcc[@]}" -I. -I"$S" "${extra[@]}" -Xcompiler -fPIC -c "$S/mmq41.cu" -o "$name.o"
g++-14 -shared "$name.o" -Wl,--version-script=mmq41.map -Wl,-z,defs -Wl,--no-as-needed "${libs[@]}" -ldl -o "$name.new"
mv "$name.new" "$name.so"
