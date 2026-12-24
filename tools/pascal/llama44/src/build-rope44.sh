set -eu
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
python3 "$S/rope44.py"
echo '{global: _Z36ggml_cuda_op_rms_norm_mul_rope_fused*; rope44_set; rope44_count; local: *;};' > rope44.map
"${nvcc[@]}" -use_fast_math -I. -I"$S" -Xcompiler -fPIC -c rope44.cu -o rope44.o
g++-14 -shared rope44.o -Wl,--version-script=rope44.map -Wl,-z,defs -Wl,--no-as-needed "${libs[@]}" -ldl -o rope44.so
