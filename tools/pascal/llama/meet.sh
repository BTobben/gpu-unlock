#!/bin/bash
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
export S="$here/src" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0
for name in ${!PASCAL_@} ${!GGML_CUDA_@};do unset "$name";done
case "${1:-}" in
  meet|kort|spec) test "$#" -eq 1 ;;
  vraag|lookup|draft) test "$#" -eq 2 ;;
  *) echo 'Gebruik bash meet.sh meet | kort | spec | draft "Je vraag" | lookup "Je vraag" | vraag "Je vraag"'; exit 2 ;;
esac
test "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = 'NVIDIA GeForce GTX 1070'
test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 6400
(cd "$here/linux-x64";sha256sum -c SHA256SUMS >&2)
python3 -c 'import shutil; assert shutil.disk_usage(".").free>12000000000'
tmp="$(mktemp -d "$PWD/pascal8.XXXXXXXX")"
cleanup() {
  cd /
  python3 - "$tmp" <<'PY'
import shutil,sys,pathlib
p=pathlib.Path(sys.argv[1])
assert p.is_absolute() and p.name.startswith('pascal8.') and not p.is_symlink()
shutil.rmtree(p)
PY
}
trap cleanup EXIT
if [[ "$1" != vraag && "$1" != lookup && "$1" != draft ]];then
    export O="$(mktemp -d "$PWD/metingen8.XXXXXXXX")"
    echo "Resultaten in $O"
    mkdir "$O"/{bench,spec,driver,checks}
    cp "$here/phase6.txt" "$here/fast.txt" "$O/"
    bash "$S/probe.sh" >"$O/driver/before.txt"
fi
cd "$tmp"
export B="$PWD/llama-b13525" C="$PWD/cudart-llama-b13525-bin-ubuntu-cuda-12.8-x64" V=""
export CUDA_CACHE_PATH="$PWD/cache" XDG_CACHE_HOME="$PWD/cache"
mkdir cache
cp -R "$here/linux-x64/." .
chmod u+x phase* stock spec*
bash -e "$S/runtime.sh" >&2
export LD_LIBRARY_PATH="$B:$C"
ln -s "$B/libggml-cuda.so" "$B/libggml-cpu-ivybridge.so" .
python3 "$S/fetch.py" 7B-Q40 >&2
if [[ "$1" = vraag || "$1" = lookup || "$1" = draft ]];then
   export PASCAL_FUSE=1 PASCAL_HEAD=7 PASCAL_TABLE="$here/phase6.txt" PASCAL_GQA_TABLE="$here/fast.txt"
   parts=(models/7B-Q40/*.gguf)
   prompt="$(printf '<|im_start|>system\nJe bent een behulpzame assistent.<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant' "$2")"$'\n'
   if [[ "$1" != vraag ]];then
       printf '%s' "$prompt" >user.txt
       export PASCAL_MULTI=1
       python3 -c 'from pathlib import Path; assert len(Path("user.txt").read_bytes())<740, "Kies een kortere vraag"'
       method=lookup
       width=3
       if [[ "$1" = draft ]];then
           python3 "$S/fetch.py" draft >&2
           files=(models/draft/*.gguf)
           method="${files[0]}"
           width=1
       fi
       ./spec8 "${parts[0]}" "$method" "$width" 128 user.txt | python3 -c 'import json,sys; d=json.loads(sys.stdin.buffer.read().decode(errors="replace"));print(d["text"]);print(round(d["tps"],2),"tokens/s",d["accepted"],"van",d["proposed"],"geaccepteerd",file=sys.stderr)'
   else
       ./phase8-completion --offline -m "${parts[0]}" -ngl 99 -c 1024 -fa on -b 128 -ub 128 -t 8 -s 61 --temp 0 --no-display-prompt --simple-io -no-cnv --perf -n 128 -p "$prompt"
   fi
   exit
fi
if [[ "$1" != spec ]];then
    python3 "$S/base.py"
    python3 "$S/tune.py"
    python3 "$S/sweep.py"
    python3 "$S/series.py"
    python3 "$S/demo.py"
fi
if [[ "$1" != kort ]];then
    python3 "$S/fetch.py" draft
    python3 "$S/spec.py" prompt p8 fd3 fl3 cuda p7 sd3 sl3
    python3 "$S/tasks.py"
    python3 "$S/lengths.py"
    python3 "$S/repeat.py"
    python3 "$S/lookup7.py"
    python3 "$S/stock-repeat.py"
    python3 "$S/check-code.py"
fi
bash "$S/probe.sh" >"$O/driver/after.txt"
python3 "$S/analyse.py" "$O"
if [[ "$1" = meet ]];then python3 "$S/plot.py" "$O";fi
