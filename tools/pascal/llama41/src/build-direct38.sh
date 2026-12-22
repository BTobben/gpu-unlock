set -eu
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
PYTHONPATH="$S" python3 -c 'from selection38 import *; s=Path(sys.argv[1]);assert code(json.loads((s/"selection38.json").read_text()))==(s/"dispatch38.cuh").read_text()' "$S"
"${nvcc[@]}" -I. -I"$S" -Xcompiler -fPIC -c "$S/direct38.cu" -o direct38.o
g++-14 -shared direct38.o -Wl,--no-as-needed "${libs[@]}" -ldl -o direct38.new
mv direct38.new direct38.so
