#!/usr/bin/env bash
# Independent run. Do not mix existing results with new telemetry.
set -eu
source "$(dirname "$0")/runtime.sh"
export O="$(mktemp -d "$PWD/results34.XXXXXXXX")"
mkdir -p "$O"/{raw,checks,driver}
cp -r "$here"/{reference,src,linux-x64,serve.sh,runtime.sh} "$O/"
export S="$O/src"
echo "Meetresultaten in $O"
tmp="$(mktemp -d "$PWD/scratch34.XXXXXXXX")"
cleanup() {
  cd /
  python3 - "$tmp" <<'PY'
from pathlib import Path
import sys,shutil
p=Path(sys.argv[1])
assert p.is_absolute() and p.name.startswith('scratch34.') and not p.is_symlink()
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
cp "$here/linux-x64/"*.so "$here/linux-x64/tokenize22" .
chmod +x tokenize22
bash "$S/prefix.sh"
bash "$S/probe.sh" >"$O/driver/before.txt"
python3 "$S/test_grid34.py"
bash "$S/series34.sh" q4:stock q4:p32 q4:p33 q2:stock k4:stock k4:p34 k5:p34 k5:stock \
    q8:stock q8:p34 q9:p34 q9:stock gemma:p34 gemma:portable gemma:stock \
    llama1:stock llama1:p34 llama1:portable lfm25:portable lfm25:stock lfm25:p34 \
    lfm3:p34 lfm3:stock lfm3:portable smol3:stock smol3:portable smol3:p34 \
    ministral:portable ministral:p34 ministral:stock q4:p34 \
    q2:portable k4:portable k5:portable q8:portable q9:portable q4:portable q2:p34
for k in llama1 lfm25 lfm3 smol3 ministral;do
    python3 "$S/test_words34.py" "$k" >"$O/checks/$k.words"
done
O="$O/edge" bash "$S/edge34.sh" q2 k4 k5 q8 q9
mkdir -p "$O/smoke"/{checks,driver}
flock -u 9
O="$O/smoke" python3 "$S/check_api.py" q2-stock q2-p34 llama1-stock llama1-p34
flock -n 9
bash "$S/probe.sh" >"$O/driver/after.txt"
O="$O/ablation" bash "$S/ablate34.sh"
bash "$S/probe.sh" >"$O/driver/final.txt"
O="$O/transfer" bash "$S/edge34.sh" gemma llama1 lfm25 lfm3 smol3 ministral
bash "$S/probe.sh" >"$O/transfer/driver/after.txt"
flock -u 9
python3 "$S/verify34.py"
python3 "$S/test_verify34.py"
python3 "$S/report34.py"
