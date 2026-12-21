set -eu
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
PYTHONPATH="$S" python3 -c 'from selection37 import *; s=Path(sys.argv[1]);assert code(json.loads((s/"selection37.json").read_text()))==(s/"dispatch37.cuh").read_text()' "$S"
python3 "$S/matrix34.py"
for name in output37 pack37;do
    flags=()
    if [ "$name" = pack37 ];then flags=(-DPACK37);fi
    "${nvcc[@]}" -I. -I"$S" -Xcompiler -fPIC "${flags[@]}" -c "$S/output37.cu" -o "$name.o"
    g++-14 -shared "$name.o" -Wl,--no-as-needed "${libs[@]}" -ldl -o "$name.new"
    mv "$name.new" "$name.so"
done
