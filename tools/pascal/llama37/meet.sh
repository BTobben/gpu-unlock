#!/usr/bin/env bash
# Independent run. Do not mix existing results with new telemetry.
set -eu
source "$(dirname "$0")/runtime.sh"
export O="$(mktemp -d "$PWD/results37.XXXXXXXX")"
mkdir -p "$O"/{raw,checks,driver}
cp -r "$here"/{reference,src,linux-x64,serve.sh,runtime.sh} "$O/"
export S="$O/src"
echo "Meetresultaten in $O"
tmp="$(mktemp -d "$PWD/scratch37.XXXXXXXX")"
cleanup() {
  cd /
  python3 - "$tmp" <<'PY'
from pathlib import Path
import sys,shutil
p=Path(sys.argv[1])
assert p.is_absolute() and p.name.startswith('scratch37.') and not p.is_symlink()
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
cp "$here/linux-x64/"*.so "$here/linux-x64/tokenize22" "$here/linux-x64/micro37" .
chmod +x tokenize22 micro37
bash "$S/prefix.sh"
bash "$S/probe.sh" >"$O/driver/before.txt"
bash "$S/series34.sh" q9:stock q9:p34 k4:p36 k4:stock k5:stock k5:p36 q4:p34 q4:stock
O="$O/micro" python3 "$S/micro37.py"
bash "$S/series34.sh" q7:stock q25:p36 q25:stock q08:stock q08:p36 lfm3:p36 lfm3:stock lfm25:stock lfm25:p36
O="$O/edge" bash "$S/edge37.sh" q7 q9 q4 k4 k5 q25 lfm3 lfm25 q08
bash "$S/rounds37.sh"
flock -u 9
mkdir -p "$O/smoke/"{checks,driver}
O="$O/smoke" python3 "$S/check_api.py" q7-stock q7-p37 q9-stock q9-p37 q4-stock q4-p37 q4-lean37 k4-stock k4-p37 k5-stock k5-p37 q25-stock q25-p37 q08-stock q08-p37 lfm3-stock lfm3-p37 lfm25-stock lfm25-p37
bash "$S/probe.sh" >"$O/driver/after.txt"
python3 "$S/verify37.py"
python3 "$S/test_verify37.py"
python3 "$S/report37.py"
