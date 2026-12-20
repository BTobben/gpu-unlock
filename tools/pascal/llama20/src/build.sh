set -eu
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
source "$S/flags.sh"
"${nvcc[@]}" -Xcompiler -fPIC -c "$S/pascal20.cu" -o pascal20.o
g++-14 -shared pascal20.o -Wl,--no-as-needed "${libs[@]}" -ldl -o pascal20.new
mv pascal20.new pascal20.so
