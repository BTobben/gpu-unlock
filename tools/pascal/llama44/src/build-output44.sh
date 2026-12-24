set -eu
source "$S/flags.sh"
python3 "$S/output44.py"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
"${nvcc[@]}" -I. -I"$S" -Xcompiler -fPIC -c output44.cu -o output44.o
g++-14 -shared output44.o -Wl,--no-as-needed "${libs[@]}" -ldl -o output44.so
