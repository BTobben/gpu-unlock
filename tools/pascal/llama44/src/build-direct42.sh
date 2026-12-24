set -eu
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
python3 "$S/direct42.py"
"${nvcc[@]}" -I. -I"$S" -Xcompiler -fPIC -c direct42.cu -o direct42.o
g++-14 -shared direct42.o -Wl,--no-as-needed "${libs[@]}" -ldl -o direct42.new
mv direct42.new direct42.so
