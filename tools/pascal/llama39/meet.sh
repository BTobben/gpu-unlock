#!/usr/bin/env bash
# Independent run. Do not mix existing results with new telemetry.
set -eu
source "$(dirname "$0")/runtime.sh"
export O="$(mktemp -d "$PWD/results39.XXXXXXXX")"
mkdir -p "$O"/{raw,checks,driver}
cp -r "$here"/{reference,src,linux-x64,serve.sh,runtime.sh} "$O/"
export S="$O/src"
echo "Meetresultaten in $O"
tmp="$(mktemp -d "$PWD/scratch39.XXXXXXXX")"
cleanup() {
  cd /
  python3 - "$tmp" <<'PY'
from pathlib import Path
import sys,shutil
p=Path(sys.argv[1])
assert p.is_absolute() and p.name.startswith('scratch39.') and not p.is_symlink()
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
cp "$here/linux-x64/"*.so "$here/linux-x64/tokenize22" "$here/linux-x64/micro39" "$here/linux-x64/attbench39" "$here/linux-x64/auxbench39" .
chmod +x tokenize22 micro39 attbench39 auxbench39
bash "$S/prefix.sh"
bash "$S/probe.sh" >"$O/driver/before.txt"
bash "$S/series34.sh" q4:stock q4:lean37 q4:p37 q4:p38 q7:p38 q7:p37 q7:stock
python3 "$S/inventory39.py" | cmp - "$S/inventory39.json"
O="$O/att" python3 "$S/attbench39.py"
O="$O/micro" python3 "$S/micro39.py"
O="$O/aux" python3 "$S/auxbench39.py"
O="$O/edge" bash "$S/edge39.sh" q4 q7
bash "$S/rounds39.sh"
flock -u 9
mkdir -p "$O/smoke/"{checks,driver}
O="$O/smoke" python3 "$S/check_api.py" q4-stock q4-p39 q7-stock q7-p39
bash "$S/probe.sh" >"$O/driver/after.txt"
python3 "$S/verify39.py"
python3 "$S/test_verify39.py"
python3 "$S/report39.py"
