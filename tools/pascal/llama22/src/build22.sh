set -eu
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
source "$S/flags.sh"
python3 "$S/make22.py"
for part in q4phase22 q9phase22;do
    "${nvcc[@]}" -I"$S" -Xcompiler -fPIC -c "$part.cu" -o "$part.o"
    g++-14 -shared "$part.o" -Wl,--no-as-needed "${libs[@]}" -ldl -o "$part.new"
    mv "$part.new" "$part.so"
done
