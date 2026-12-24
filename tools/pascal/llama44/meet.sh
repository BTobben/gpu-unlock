#!/usr/bin/env bash
# Independent run. Do not mix existing results with new telemetry.
set -eu
unset LLAMA_API_KEY PASCAL_KEY_FILE
source "$(dirname "$0")/runtime.sh"
export O="$(mktemp -d "$PWD/results44.XXXXXXXX")"
mkdir -p "$O"/{raw,checks,driver}
cp -r "$here"/{reference,src,linux-x64,serve.sh,runtime.sh} "$O/"
export S="$O/src"
echo "Meetresultaten in $O"
tmp="$(mktemp -d "$PWD/scratch44.XXXXXXXX")"
cleanup() {
  cd /
  python3 - "$tmp" <<'PY'
from pathlib import Path
import sys,shutil
p=Path(sys.argv[1])
assert p.is_absolute() and p.name.startswith('scratch44.') and not p.is_symlink()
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
(( $(df -B1 --output=avail . | tail -1) >= 1000000000 )) || exit 1
cp "$here/linux-x64/"*.so "$here/linux-x64/"{tokenize22,locate44,replay44} .
chmod +x tokenize22 locate44 replay44
bash "$S/prefix.sh"
python3 "$S/weights.py" q4
touch q4.verified
bash "$S/probe.sh" >"$O/driver/before.txt"
O="$O/trace" python3 "$S/locate44.py"
bash "$S/series34.sh" q4:stock q4:p41 q4:p44 q4:p43
O="$O/joint" python3 "$S/replay44.py"
flock -u 9
mkdir -p "$O/smoke/"{checks,driver}
O="$O/smoke" python3 "$S/check_api.py" q4-stock q4-p44
bash "$S/probe.sh" >"$O/driver/after.txt"
python3 "$S/verify44.py"
python3 "$S/test_verify44.py"
python3 "$S/report44.py"
