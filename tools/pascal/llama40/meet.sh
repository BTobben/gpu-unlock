#!/usr/bin/env bash
# Independent run. Do not mix existing results with new telemetry.
set -eu
source "$(dirname "$0")/runtime.sh"
export O="$(mktemp -d "$PWD/results40.XXXXXXXX")"
mkdir -p "$O"/{raw,checks,driver}
cp -r "$here"/{reference,src,linux-x64,serve.sh,runtime.sh} "$O/"
export S="$O/src"
echo "Meetresultaten in $O"
tmp="$(mktemp -d "$PWD/scratch40.XXXXXXXX")"
cleanup() {
  cd /
  python3 - "$tmp" <<'PY'
from pathlib import Path
import sys,shutil
p=Path(sys.argv[1])
assert p.is_absolute() and p.name.startswith('scratch40.') and not p.is_symlink()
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
cp "$here/linux-x64/"*.so "$here/linux-x64/tokenize22" .
chmod +x tokenize22
bash "$S/prefix.sh"
bash "$S/probe.sh" >"$O/driver/before.txt"
bash "$S/series34.sh" q4:stock q4:p39 q4:core40 q4:p40
O="$O/branches" bash "$S/branches40.sh" q4
O="$O/edge" bash "$S/edge40.sh" q4
O="$O/repeat2" bash "$S/series34.sh" q4:p40 q4:core40 q4:p39 q4:stock
O="$O/first" bash "$S/first40.sh"
flock -u 9
mkdir -p "$O/smoke/"{checks,driver}
O="$O/smoke" python3 "$S/check_api.py" q4-stock q4-p40 q4-core40
bash "$S/probe.sh" >"$O/driver/after.txt"
python3 "$S/verify40.py"
python3 "$S/test_verify40.py"
python3 "$S/report40.py"
