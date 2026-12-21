#!/usr/bin/env bash
# Independent run. Do not mix existing results with new telemetry.
set -eu
source "$(dirname "$0")/runtime.sh"
export O="$(mktemp -d "$PWD/results38.XXXXXXXX")"
mkdir -p "$O"/{raw,checks,driver}
cp -r "$here"/{reference,src,linux-x64,serve.sh,runtime.sh} "$O/"
export S="$O/src"
echo "Meetresultaten in $O"
tmp="$(mktemp -d "$PWD/scratch38.XXXXXXXX")"
cleanup() {
  cd /
  python3 - "$tmp" <<'PY'
from pathlib import Path
import sys,shutil
p=Path(sys.argv[1])
assert p.is_absolute() and p.name.startswith('scratch38.') and not p.is_symlink()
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
cp "$here/linux-x64/"*.so "$here/linux-x64/tokenize22" "$here/linux-x64/micro38" "$here/linux-x64/attbench38" .
chmod +x tokenize22 micro38 attbench38
bash "$S/prefix.sh"
bash "$S/probe.sh" >"$O/driver/before.txt"
bash "$S/series34.sh" q4:stock q4:lean37 q4:p37 q7:p37 q7:stock q9:stock q9:p37
python3 "$S/inventory38.py" | cmp - "$S/inventory38.json"
O="$O/micro" python3 "$S/micro38.py"
O="$O/att" python3 "$S/attbench38.py"
O="$O/edge" bash "$S/edge38.sh" q4 q7 q9
bash "$S/rounds38.sh"
O="$O/extra" bash "$S/extra38.sh"
flock -u 9
mkdir -p "$O/smoke/"{checks,driver}
O="$O/smoke" python3 "$S/check_api.py" q4-stock q4-p38 q7-stock q7-p38 q9-stock q9-p38 q9-mat38
bash "$S/probe.sh" >"$O/driver/after.txt"
python3 "$S/verify38.py"
python3 "$S/test_verify38.py"
python3 "$S/report38.py"
