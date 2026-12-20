# Optional audit only. Build in an isolated folder. Never install this module.
set -eu
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
source "$S/flags.sh"
mkdir fallback30
(
  cd fallback30
  python3 "$S/make22.py"
  python3 "$S/make29.py"
  python3 - <<'PY'
from pathlib import Path
src=Path('q4phase29.cu').read_text()
a='if(free<bytes+'
assert src.count(a)==1
p='''const bool probe=!strcmp(w->name,"blk.31.attn_q.weight");
    if (probe)fprintf(stderr,"P30 fallback %s bytes=%zu\\n",w->name,bytes);
    if(probe || free<bytes+'''
Path('probe.cu').write_text(src.replace(a,p))
PY
)
"${nvcc[@]}" -Ifallback30 -I"$S" -Xcompiler -fPIC -c fallback30/probe.cu -o fallback30/probe.o
g++-14 -shared fallback30/probe.o -Wl,--no-as-needed "${libs[@]}" -ldl -o fallback30/q4phase29.so
