#!/usr/bin/env bash
# Reuse one verified set of weights, libraries for every variant.
set -euo pipefail
umask 077
unset PYTHONOPTIMIZE
ulimit -c 0
here="$(cd "$(dirname "$0")" && pwd)"
export O="$(mktemp -d "$PWD/meting19.XXXXXXXX")"
echo "Resultaten in $O"
cp -r "$here"/{src,linux-x64,serve.sh} "$O/"
mkdir -p "$O"/{driver,raw,repeat,checks,modern,integrity}
export S="$O/src" PYTHONDONTWRITEBYTECODE=1
default="$here/../fase10-runtime"
if [[ "$(basename "$(dirname "$here")")" == outputs && -d "$here/../../work" ]];then default="$here/../../work/fase10-runtime";fi
export R="$(realpath -m "${PASCAL_DIR:-$default}")"
[[ "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = "NVIDIA GeForce GTX 1070" ]]
PASCAL_MODE19=replay PASCAL_DIR="$R" bash "$here/serve.sh" prepare
tmp="$(mktemp -d "$PWD/pascal19.XXXXXXXX")"
cleanup() {
  cd /
  python3 - "$tmp" <<'PY'
import sys,pathlib,shutil
p=pathlib.Path(sys.argv[1])
assert p.is_absolute() and p.name.startswith('pascal19.') and not p.is_symlink()
shutil.rmtree(p)
PY
}
trap cleanup EXIT
trap 'exit 130' INT TERM
cd "$tmp"
for x in ${!PASCAL_@} ${!LLAMA_ARG_@} ${!GGML_CUDA_@};do unset "$x";done
export B="$R/llama-b13525" C="$R/cudart-llama-b13525-bin-ubuntu-cuda-12.8-x64" V=""
export CUDA_CACHE_PATH="$R/cache" XDG_CACHE_HOME="$R/cache" LD_LIBRARY_PATH="$B:$C"
unset MICRO14 TRACE14 PASCAL14
ln -s "$R"/{models,libggml*.so} .
install -m755 "$O/linux-x64"/{server18,server19,audit.so} .
(( $(df -B1 --output=avail . | tail -1) >= 7000000000 )) || exit 1
bash "$S/prefix.sh"
bash "$S/probe.sh" >"$O/driver/before.txt"
tags=(stock pick replay select hybrid)
(
    flock -n 9 || exit 1
    python3 "$S/bench.py" "${tags[@]}"
    python3 "$S/bench.py" stock-test pick-test replay-test select-test hybrid-test
    python3 "$S/integrity.py" --audit
    python3 "$S/trace14.py" "${tags[@]}"
    if [[ "${1:-}" = modern ]];then
        for model in lfm3-long q4 lfm25 q2-qa gemma ministral q9;do
            python3 "$S/weights.py" "${model%%-*}"
            python3 "$S/suite.py" "$model"
            test -s "$O/modern/$model.jsonl"
            python3 "$S/compare.py"
            python3 - "$model" <<'PYMODEL'
from pathlib import Path
import json,os,sys
tag=sys.argv[1]
record=json.loads((Path(os.environ['O'])/'modellen.json').read_text())[tag]
assert record['16384']['requests']==5
model=json.loads((Path(os.environ['S'])/'modern.json').read_text())[tag.split('-')[0]]
p=Path('weights')/model['name']
assert p.parent==Path('weights') and p.suffix=='.gguf' and not p.is_symlink() and p.stat().st_size==model['size']
p.unlink()
PYMODEL
        done
    fi
) 9>"$R/.server.lock"
python3 "$S/check_api.py"
bash "$S/probe.sh" >"$O/driver/after.txt"
for job in analyse controle plot answers compare;do python3 "$S/$job.py";done
