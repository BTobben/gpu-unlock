set -eu
source "$S/flags.sh"
# Same immutable 64-row cap and tensors. Leave at least 268 MiB after
# each optional allocation, including room for the GPU checkpoint.
test "$(grep -c '297ull<<20' "$S/prefix26.cu")" = 1
sed 's/297ull<<20/268ull<<20/' "$S/prefix26.cu" > more26.cu
"${nvcc[@]}" -Xcompiler -fPIC -c more26.cu -o more26.o
g++-14 -shared more26.o -Wl,--no-as-needed "${libs[@]}" -ldl -o more26.new
mv more26.new more26.so
