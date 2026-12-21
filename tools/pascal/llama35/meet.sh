#!/usr/bin/env bash
# Independent run. Do not mix existing results with new telemetry.
set -eu
source "$(dirname "$0")/runtime.sh"
export O="$(mktemp -d "$PWD/results35.XXXXXXXX")"
mkdir -p "$O"/{raw,checks,driver}
cp -r "$here"/{reference,src,linux-x64,serve.sh,runtime.sh} "$O/"
export S="$O/src"
echo "Meetresultaten in $O"
tmp="$(mktemp -d "$PWD/scratch35.XXXXXXXX")"
cleanup() {
  cd /
  python3 - "$tmp" <<'PY'
from pathlib import Path
import sys,shutil
p=Path(sys.argv[1])
assert p.is_absolute() and p.name.startswith('scratch35.') and not p.is_symlink()
shutil.rmtree(p)
PY
}
trap cleanup EXIT
trap 'exit 130' INT TERM
model_dir="$(realpath -m "${PASCAL_MODEL_DIR:-$R}")"
mkdir -p "$model_dir/weights"
cd "$tmp"
ln -s "$model_dir/weights" weights
(( $(df -B1 --output=avail . | tail -1) >= 6000000000 )) || exit 1
cp "$here/linux-x64/"*.so "$here/linux-x64/tokenize22" "$here/linux-x64/micro35" .
chmod +x tokenize22 micro35
bash "$S/prefix.sh"
bash "$S/probe.sh" >"$O/driver/before.txt"
bash "$S/series34.sh" k4:stock k4:p34 k5:p34 k5:stock
O="$O/edge" bash "$S/edge35.sh" k4:stock k5:stock
O="$O/micro" python3 "$S/micro35.py"
O="$O/edge" bash "$S/edge35.sh" k4:p35 k5:p35
PYTHONPATH="$S" python3 -c 'from verify35 import *; print(edge(root))'
bash "$S/rounds35.sh"
flock -u 9
mkdir -p "$O/smoke/"{checks,driver}
O="$O/smoke" python3 "$S/check_api.py" k4-stock k4-p35 k5-stock k5-p35
bash "$S/probe.sh" >"$O/driver/after.txt"
python3 "$S/verify35.py"
python3 "$S/test_verify35.py"
python3 "$S/report35.py"
