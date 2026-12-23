set -eu
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
PYTHONPATH="$S" python3 -c 'from selection36 import *; s=Path(sys.argv[1]);assert code(json.loads((s/"selection36.json").read_text()))==(s/"dispatch36.cuh").read_text()' "$S"
for name in matrix36 port36;do
    flags=()
    if [ "$name" = port36 ];then flags=(-DPORT36);fi
    "${nvcc[@]}" -I"$S" -Xcompiler -fPIC "${flags[@]}" -c "$S/matrix36.cu" -o "$name.o"
    g++-14 -shared "$name.o" -Wl,--no-as-needed "${libs[@]}" -ldl -o "$name.new"
    mv "$name.new" "$name.so"
done
