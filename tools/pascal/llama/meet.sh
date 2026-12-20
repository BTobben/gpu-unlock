#!/usr/bin/env bash
# Independent run with a separate result directory. Clean transient files even on failure.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
export O="$(mktemp -d "$PWD/meting10.XXXXXXXX")"
echo "Resultaten in $O"
cp -r "$here"/{src,linux-x64,serve.sh,fast.txt,phase6.txt,profile.txt} "$O/"
mkdir -p "$O"/{driver,raw,checks}
export S="$O/src" PYTHONDONTWRITEBYTECODE=1
tmp="$(mktemp -d "$PWD/pascal10.XXXXXXXX")"
cleanup() {
  cd /
  python3 - "$tmp" <<'PY'
import sys,pathlib,shutil
p=pathlib.Path(sys.argv[1])
assert p.is_absolute() and p.name.startswith('pascal10.') and not p.is_symlink()
shutil.rmtree(p)
PY
}
trap cleanup EXIT
trap 'exit 130' INT TERM
cd "$tmp"
for x in ${!PASCAL_@} ${!LLAMA_ARG_@} ${!GGML_CUDA_@};do unset "$x";done
[[ "$(nvidia-smi --query-gpu=name --format=csv,noheader)" == 'NVIDIA GeForce GTX 1070' ]]
python3 -c 'import shutil;assert shutil.disk_usage(".").free>12000000000'
bash "$S/probe.sh" >"$O/driver/before.txt"
PASCAL_DIR="$tmp" bash "$O/serve.sh" prepare
export B="$PWD/llama-b13525" C="$PWD/cudart-llama-b13525-bin-ubuntu-cuda-12.8-x64" V=""
export CUDA_CACHE_PATH="$PWD/cache" XDG_CACHE_HOME="$PWD/cache" LD_LIBRARY_PATH="$B:$C"
install -m755 "$O/linux-x64/spec-stock" "$O/linux-x64/compare" .
bash "$S/prefix.sh"
python3 "$S/warm.py"
python3 "$S/bench.py" stock stock-q8-longonly quick fase10
python3 "$S/check_api.py"
python3 "$S/check_joint.py"
python3 "$S/bench.py" fase10-q8-longonly
bash "$S/probe.sh" >"$O/driver/after.txt"
python3 "$S/analyse.py"
