set -eu
python3 "$S/ops30.py"
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
echo '{global: ggml_backend_graph_compute_async; _Z19ggml_cuda_op_swigluR*; _Z22quantize_mmq_q8_1_cuda*; _Z22quantize_row_q8_1_cuda*; local: *;};' > fuse30.map
for kind in fuse30 check30;do
    opt=()
    if [[ $kind == check30 ]];then opt=(-DVERIFY26);fi
    "${nvcc[@]}" -use_fast_math "${opt[@]}" -Xcompiler -fPIC -c "fuse30.cu" -o "$kind.o"
    g++-14 -shared "$kind.o" -Wl,--version-script=fuse30.map -Wl,-z,defs -Wl,--no-as-needed "${libs[@]}" -ldl -o "$kind.new"
    mv "$kind.new" "$kind.so"
done
