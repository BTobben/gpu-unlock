#!/usr/bin/env bash
# Reuse one verified set of weights, libraries for every variant.
set -euo pipefail
umask 077
ulimit -c 0
here="$(cd "$(dirname "$0")" && pwd)"
export O="$(mktemp -d "$PWD/meting17.XXXXXXXX")"
echo "Resultaten in $O"
cp -r "$here"/{src,linux-x64,serve.sh} "$O/"
mkdir -p "$O"/{driver,raw,repeat,checks}
export S="$O/src" PYTHONDONTWRITEBYTECODE=1
default="$here/../fase10-runtime"
if [[ "$(basename "$(dirname "$here")")" == outputs && -d "$here/../../work" ]];then default="$here/../../work/fase10-runtime";fi
export R="$(realpath -m "${PASCAL_DIR:-$default}")"
[[ "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = "NVIDIA GeForce GTX 1070" ]]
PASCAL_MODE17=duo PASCAL_DIR="$R" bash "$here/serve.sh" prepare
tmp="$(mktemp -d "$PWD/pascal17.XXXXXXXX")"
cleanup() {
  cd /
  python3 - "$tmp" <<'PY'
import sys,pathlib,shutil
p=pathlib.Path(sys.argv[1])
assert p.is_absolute() and p.name.startswith('pascal17.') and not p.is_symlink()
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
install -m755 "$O/linux-x64"/{server16,server17,probe17,profile17,audit.so} .
install -m755 "$O/linux-x64/pascal-server15" ./pascal-server
(( $(df -B1 --output=avail . | tail -1) >= 7000000000 )) || exit 1
bash "$S/prefix.sh"
bash "$S/probe.sh" >"$O/driver/before.txt"
tags=(stock attention single neural direct duo trio)
(
    flock -n 9 || exit 1
    python3 "$S/check_probe.py"
    python3 "$S/bench.py" "${tags[@]}"
) 9>"$R/.server.lock"
python3 "$S/check_api.py"
bash "$S/probe.sh" >"$O/driver/after.txt"
python3 "$S/trace14.py" "${tags[@]}"
for job in analyse controle plot answers stages;do python3 "$S/$job.py";done
