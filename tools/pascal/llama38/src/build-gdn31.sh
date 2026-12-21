set -eu
python3 "$S/gdn31.py"
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
echo '{global: phase31_*; _Z21ggml_cuda_op_ssm_convR*; _Z*ggml_cuda_op_gated_delta_net*; local: *;};' >gdn31.map
"${nvcc[@]}" -use_fast_math -Xcompiler -fPIC -c -I"$S" gdn31.cu -o gdn31.o
g++-14 -shared gdn31.o -Wl,--version-script=gdn31.map -Wl,-z,defs -Wl,--no-as-needed "${libs[@]}" -ldl -o gdn31.new
mv gdn31.new gdn31.so
