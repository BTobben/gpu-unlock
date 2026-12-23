set -eu
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
PYTHONPATH="$S" python3 -c 'from selection41 import *; s=Path(sys.argv[1]);assert code(json.loads((s/"selection41.json").read_text()))==(s/"dispatch41.cuh").read_text()' "$S"
python3 "$S/direct41.py"
"${nvcc[@]}" -I. -I"$S" -Xcompiler -fPIC -c direct41.cu -o direct41.o
g++-14 -shared direct41.o -Wl,--no-as-needed "${libs[@]}" -ldl -o direct41.new
mv direct41.new direct41.so
