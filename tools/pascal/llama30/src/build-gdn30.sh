set -eu
python3 "$S/gdn30.py"
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
echo '{global: phase30_*; _Z21ggml_cuda_op_ssm_convR*; _Z*ggml_cuda_op_gated_delta_net*; local: *;};' >gdn30.map
"${nvcc[@]}" -use_fast_math -Xcompiler -fPIC -c -I"$S" gdn30.cu -o gdn30.o
g++-14 -shared gdn30.o -Wl,--version-script=gdn30.map -Wl,-z,defs -Wl,--no-as-needed "${libs[@]}" -ldl -o gdn30.new
mv gdn30.new gdn30.so
