set -eu
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
source "$S/flags.sh"
"${nvcc[@]}" -Xcompiler -fPIC -c "$S/pascal9.cu" -o pascal9.o
g++-14 -shared pascal9.o -Wl,--no-as-needed "${libs[@]}" -ldl -o pascal9.new
mv pascal9.new pascal9.so
