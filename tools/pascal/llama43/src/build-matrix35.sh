set -eu
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
"${nvcc[@]}" -I"$S" -Xcompiler -fPIC -c "$S/matrix35.cu" -o matrix35.o
g++-14 -shared matrix35.o -Wl,--no-as-needed "${libs[@]}" -ldl -o matrix35.new
mv matrix35.new matrix35.so
