#!/usr/bin/env bash
# Reuse one verified set of weights, libraries and indexes for every variant.
set -euo pipefail
umask 077
ulimit -c 0
here="$(cd "$(dirname "$0")" && pwd)"
export O="$(mktemp -d "$PWD/meting13.XXXXXXXX")"
echo "Resultaten in $O"
cp -r "$here"/{src,linux-x64,serve.sh,fast.txt,phase6.txt,profile.txt,reuse.txt} "$O/"
mkdir -p "$O"/{driver,raw,repeat,checks}
export S="$O/src" PYTHONDONTWRITEBYTECODE=1
default="$here/../fase10-runtime"
if [[ "$(basename "$(dirname "$here")")" == outputs && -d "$here/../../work" ]];then default="$here/../../work/fase10-runtime";fi
export R="$(realpath -m "${PASCAL_DIR:-$default}")"
[[ "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = "NVIDIA GeForce GTX 1070" ]]
PASCAL_PREDICTOR13=joint PASCAL_DIR="$R" bash "$here/serve.sh" prepare
tmp="$(mktemp -d "$PWD/pascal13.XXXXXXXX")"
cleanup() {
  cd /
  python3 - "$tmp" <<'PY'
import sys,pathlib,shutil
p=pathlib.Path(sys.argv[1])
assert p.is_absolute() and p.name.startswith('pascal13.') and not p.is_symlink()
shutil.rmtree(p)
PY
}
trap cleanup EXIT
trap 'exit 130' INT TERM
cd "$tmp"
for x in ${!PASCAL_@} ${!LLAMA_ARG_@} ${!GGML_CUDA_@};do unset "$x";done
export B="$R/llama-b13525" C="$R/cudart-llama-b13525-bin-ubuntu-cuda-12.8-x64" V=""
export CUDA_CACHE_PATH="$R/cache" XDG_CACHE_HOME="$R/cache" LD_LIBRARY_PATH="$B:$C"
ln -s "$R"/{models,*.idx,libggml*.so} .
install -m755 "$O/linux-x64/server12" "$O/linux-x64/column-test" "$O/linux-x64/server13-single" "$O/linux-x64/server13-joint" .
install -m755 "$O/linux-x64/pascal-server13" ./pascal-server
bash "$S/prefix.sh"
bash "$S/probe.sh" >"$O/driver/before.txt"
(
    flock -n 9 || exit 1
    python3 "$S/bench.py" fase12 stock fase13-single
    python3 "$S/column-check.py"
    python3 "$S/bench.py" fase13-joint fase13-index fase13-packed fase13-duo fase13-reuse
) 9>"$R/.server.lock"
python3 "$S/check_api.py"
bash "$S/probe.sh" >"$O/driver/after.txt"
python3 "$S/analyse.py"
python3 "$S/controle.py"
python3 "$S/plot.py"
python3 "$S/answers.py"
