set -eu
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
"${nvcc[@]}" -I. -I"$S" -Xcompiler -fPIC -c "$S/trace44.cu" -o trace44.o
g++-14 -shared trace44.o -Wl,--no-as-needed "${libs[@]}" -ldl -o trace44.so
