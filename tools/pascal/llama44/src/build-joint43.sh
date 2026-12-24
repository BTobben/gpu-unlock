set -eu
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
"${nvcc[@]}" -I. -I"$S" -Xcompiler -fPIC -c "$S/joint43.cu" -o joint43.o
g++-14 -shared joint43.o -Wl,--no-as-needed "${libs[@]}" -ldl -o joint43.so
