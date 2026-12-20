#!/bin/bash
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
export S="$here/src" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0
for name in ${!PASCAL_@} ${!GGML_CUDA_@};do unset "$name";done
case "${1:-}" in
  meet|kernels|sessie) test "$#" -eq 1 ;;
  vraag) test "$#" -eq 2 ;;
  *) echo 'Gebruik bash meet.sh meet | kernels | sessie | vraag "Je vraag"'; exit 2 ;;
esac
test "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = 'NVIDIA GeForce GTX 1070'
test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 6400
(cd "$here/linux-x64";sha256sum -c SHA256SUMS >&2)
python3 -c 'import shutil; assert shutil.disk_usage(".").free>12000000000'
tmp="$(mktemp -d "$PWD/pascal9.XXXXXXXX")"
cleanup() {
  cd /
  python3 - "$tmp" <<'PY'
import shutil,sys,pathlib
p=pathlib.Path(sys.argv[1])
assert p.is_absolute() and p.name.startswith('pascal9.') and not p.is_symlink()
shutil.rmtree(p)
PY
}
trap cleanup EXIT
if [[ "$1" = meet || "$1" = kernels ]];then
    export O="$(mktemp -d "$PWD/metingen9.XXXXXXXX")"
    echo "Resultaten in $O"
    mkdir "$O"/{raw,driver,checks}
    cp "$here/phase6.txt" "$here/fast.txt" "$here/profile.txt" "$O/"
    bash "$S/probe.sh" >"$O/driver/before.txt"
fi
cd "$tmp"
export B="$PWD/llama-b13525" C="$PWD/cudart-llama-b13525-bin-ubuntu-cuda-12.8-x64" V=""
export CUDA_CACHE_PATH="$PWD/cache" XDG_CACHE_HOME="$PWD/cache"
mkdir cache
cp -R "$here/linux-x64/." .
chmod u+x steady* budget* gram* index* spec* stock*
bash -e "$S/runtime.sh" >&2
export LD_LIBRARY_PATH="$B:$C"
ln -s "$B/libggml-cuda.so" "$B/libggml-cpu-ivybridge.so" .
python3 "$S/fetch.py" 7B-Q40 >&2
if [[ "$1" != kernels ]];then
    bash "$S/corpus.sh" >&2
    tail -1 "$here/checks/corpus.txt" | sha256sum -c - >&2
fi
if [[ "$1" = vraag || "$1" = sessie ]];then
    export PASCAL_TABLE="$here/phase6.txt" PASCAL_GQA_TABLE="$here/fast.txt" PASCAL_PROFILE="$here/profile.txt"
    export PASCAL_FUSE=1 PASCAL_HEAD=7 PASCAL_MULTI=1 PASCAL_ALGO=b
    parts=(models/7B-Q40/*.gguf)
    ask_once(){
        printf '<|im_start|>system\nJe bent een behulpzame assistent.<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n' "$1" >user.txt
        if [[ $(wc -c <user.txt) -ge 740 ]];then echo "Kies een kortere vraag." >&2;return;fi
        ./steady9 "${parts[0]}" lookup 3 128 user.txt 2>diagnose.log | python3 -c 'import json,sys
d=json.loads(sys.stdin.buffer.read().decode(errors="replace"))
print(d["text"])
print(round(d["tps"],2),"tokens/s tijdens generatie,",round(d["total_tps"],2),"inclusief prompt,",d["accepted"],"van",d["proposed"],"voorstellen geaccepteerd",file=sys.stderr)' || { tail -12 diagnose.log >&2;exit 1; }
    }
    if [[ "$1" = vraag ]];then ask_once "$2";else
        while read -r -p 'Vraag (leeg om te stoppen) > ' q && test -n "$q";do ask_once "$q";done
    fi
    exit
fi
python3 "$S/tune.py"
# Keep the measured profile unchanged for comparisons. Derive a local recommendation separately.
mkdir "$O/advies";cp "$O/events.csv" "$O/advies/"
python3 "$S/choose.py" "$O/advies"
python3 "$S/fixed.py"
if [[ "$1" = meet ]];then
    python3 "$S/fetch.py" draft
    python3 "$S/run.py" s00 p00 pd1 pl1 sd1
    python3 "$S/run.py" na3 nl3 nd1 sa3
    python3 "$S/run.py" ng3 sg3
    python3 "$S/repeat.py"
    python3 "$S/budget.py"
    python3 "$S/steady.py"
    python3 "$S/holdout.py"
fi
bash "$S/probe.sh" >"$O/driver/after.txt"
python3 "$S/analyse.py" "$O"
if [[ "$1" = meet ]];then python3 "$S/plot.py" "$O";fi
