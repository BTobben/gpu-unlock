#!/usr/bin/env bash
# Independent run. Do not mix existing results with new telemetry.
set -eu
source "$(dirname "$0")/runtime.sh"
export O="$(mktemp -d "$PWD/results42.XXXXXXXX")"
mkdir -p "$O"/{raw,checks,driver}
cp -r "$here"/{reference,src,linux-x64,serve.sh,runtime.sh} "$O/"
export S="$O/src"
echo "Meetresultaten in $O"
tmp="$(mktemp -d "$PWD/scratch42.XXXXXXXX")"
cleanup() {
  cd /
  python3 - "$tmp" <<'PY'
from pathlib import Path
import sys,shutil
p=Path(sys.argv[1])
assert p.is_absolute() and p.name.startswith('scratch42.') and not p.is_symlink()
shutil.rmtree(p)
PY
}
trap cleanup EXIT
trap 'exit 130' INT TERM
model_dir="$(realpath -m "${PASCAL_MODEL_DIR:-$R}")"
mkdir -p "$model_dir/weights" "$model_dir/models"
cd "$tmp"
ln -s "$model_dir/weights" weights
ln -s "$model_dir/models" models
(( $(df -B1 --output=avail . | tail -1) >= 6000000000 )) || exit 1
cp "$here/linux-x64/"*.so "$here/linux-x64/"{tokenize22,micro42,attbench42,band42} .
chmod +x tokenize22 micro42 attbench42 band42
bash "$S/prefix.sh"
bash "$S/probe.sh" >"$O/driver/before.txt"
bash "$S/series34.sh" q4:stock q4:p41
O="$O/micro" python3 "$S/micro42.py"
O="$O/micro2" python3 "$S/micro42.py"
bash "$S/series34.sh" q4:weights42
O="$O/att42" python3 "$S/attbench42.py"
O="$O/band" python3 "$S/band42.py"
O="$O/att2" python3 "$S/attbench42.py"
bash "$S/series34.sh" q4:p42
O="$O/repeat2" bash "$S/series34.sh" q4:p42 q4:weights42 q4:p41 q4:stock
O="$O/edge" bash "$S/edge42.sh" q4
O="$O/first" bash "$S/first42.sh"
O="$O/branches" bash "$S/branches42.sh" q4
O="$O/repeat3" bash "$S/series34.sh" q4:weights42 q4:stock q4:p42 q4:p41
O="$O/long" bash "$S/long42.sh"
flock -u 9
mkdir -p "$O/smoke/"{checks,driver}
O="$O/smoke" python3 "$S/check_api.py" q4-stock q4-p42 q4-weights42 q4-p41
bash "$S/probe.sh" >"$O/driver/after.txt"
python3 "$S/verify42.py"
python3 "$S/test_verify42.py"
python3 "$S/report42.py"
