set -eu
python3 "$S/ops40.py"
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
echo '{global: ggml_backend_graph_compute_async; _Z19ggml_cuda_op_swigluR*; _Z22quantize_mmq_q8_1_cuda*; _Z22quantize_row_q8_1_cuda*; local: *;};' > fuse40.map
for kind in fuse40 check40;do
    opt=()
    if [[ $kind == check40 ]];then opt=(-DVERIFY26);fi
    "${nvcc[@]}" -use_fast_math "${opt[@]}" -Xcompiler -fPIC -c "fuse40.cu" -o "$kind.o"
    g++-14 -shared "$kind.o" -Wl,--version-script=fuse40.map -Wl,-z,defs -Wl,--no-as-needed "${libs[@]}" -ldl -o "$kind.new"
    mv "$kind.new" "$kind.so"
done
