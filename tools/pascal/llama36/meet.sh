#!/usr/bin/env bash
# Independent run. Do not mix existing results with new telemetry.
set -eu
source "$(dirname "$0")/runtime.sh"
export O="$(mktemp -d "$PWD/results36.XXXXXXXX")"
mkdir -p "$O"/{raw,checks,driver}
cp -r "$here"/{reference,src,linux-x64,serve.sh,runtime.sh} "$O/"
export S="$O/src"
echo "Meetresultaten in $O"
tmp="$(mktemp -d "$PWD/scratch36.XXXXXXXX")"
cleanup() {
  cd /
  python3 - "$tmp" <<'PY'
from pathlib import Path
import sys,shutil
p=Path(sys.argv[1])
assert p.is_absolute() and p.name.startswith('scratch36.') and not p.is_symlink()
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
cp "$here/linux-x64/"*.so "$here/linux-x64/tokenize22" "$here/linux-x64/micro36" .
chmod +x tokenize22 micro36
bash "$S/prefix.sh"
bash "$S/probe.sh" >"$O/driver/before.txt"
bash "$S/series34.sh" lfm25:stock lfm25:p34 lfm3:p34 lfm3:stock k4:stock k4:p35 k5:p35 k5:stock
O="$O/micro" python3 "$S/micro36.py"
bash "$S/series34.sh" q08:stock q25:stock q25:base q08:base
python3 "$S/inventory36.py" | cmp - "$S/inventory36.json"
O="$O/edge" bash "$S/edge36.sh" lfm25 lfm3 q08 q25 k4 k5
bash "$S/rounds36.sh"
flock -u 9
mkdir -p "$O/smoke/"{checks,driver}
O="$O/smoke" python3 "$S/check_api.py" lfm25-stock lfm25-p36 lfm3-stock lfm3-p36 q08-stock q08-p36 q25-stock q25-p36 k4-stock k4-p36 k5-stock k5-p36
flock -w 120 9
bash "$S/confirm36.sh"
bash "$S/probe.sh" >"$O/driver/after.txt"
python3 "$S/verify36.py"
python3 "$S/test_verify36.py"
python3 "$S/report36.py"
