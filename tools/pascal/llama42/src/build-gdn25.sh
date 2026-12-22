set -eu
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
echo '{global: _Z*ggml_cuda_op_gated_delta_net*; local: *;};' >gdn25.map
"${nvcc[@]}" -use_fast_math -Xcompiler -fPIC -c "$S/gdn25.cu" -o gdn25.o
g++-14 -shared gdn25.o -Wl,--version-script=gdn25.map -Wl,-z,defs -Wl,--no-as-needed "${libs[@]}" -ldl -o gdn25.new
mv gdn25.new gdn25.so
