set -eu
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
PYTHONPATH="$S" python3 -c 'from selection39 import *; s=Path(sys.argv[1]);assert code(json.loads((s/"selection39.json").read_text()))==(s/"dispatch39.cuh").read_text()' "$S"
"${nvcc[@]}" -I. -I"$S" -Xcompiler -fPIC -c "$S/direct39.cu" -o direct39.o
g++-14 -shared direct39.o -Wl,--no-as-needed "${libs[@]}" -ldl -o direct39.new
mv direct39.new direct39.so
