set -eu
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
source "$S/flags.sh"
"${nvcc[@]}" -Xcompiler -fPIC -c "$S/extra4.cu" -o extra4.o
g++-14 -shared extra4.o -Wl,--no-as-needed "${libs[@]}" -ldl -o extra4.new
mv extra4.new extra4.so
