#!/usr/bin/env bash
# Independent run. Do not mix existing results with new telemetry.
set -eu
source "$(dirname "$0")/runtime.sh"
export O="$(mktemp -d "$PWD/results33.XXXXXXXX")"
mkdir -p "$O"/{raw,checks,driver}
cp -r "$here"/{reference,src,linux-x64,serve.sh,runtime.sh} "$O/"
export S="$O/src"
echo "Meetresultaten in $O"
tmp="$(mktemp -d "$PWD/scratch33.XXXXXXXX")"
cleanup() {
  cd /
  python3 - "$tmp" <<'PY'
from pathlib import Path
import sys,shutil
p=Path(sys.argv[1])
assert p.is_absolute() and p.name.startswith('scratch33.') and not p.is_symlink()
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
python3 "$S/weights.py" q4
python3 "$S/test_bpe23.py" > "$O/checks/tokenizer.txt"
bash "$S/probe.sh" >"$O/driver/before.txt"
for name in stock-chat stock-chat-mix stock-chat-boundary stock-chat-fine \
            p32-chat p32-chat-mix p32-chat-boundary p32-chat-fine \
            p33-chat p33-chat-mix p33-chat-boundary p33-chat-fine \
            stock-chat-sse-clean p32-chat-sse-clean p33-chat-sse-clean \
            p33-chat-mix-sse-clean p32-chat-mix-sse-clean stock-chat-mix-sse-clean \
            p33-chat-nopack-mix-sse-clean p32-chat-repeat-sse-clean p33-chat-repeat-sse-clean stock-chat-repeat-sse-clean;do
    tag="q4-$name"
    python3 "$S/run.py" "$tag"
    if [[ $tag != *-clean ]];then
        python3 "$S/trace.py" "$tag"
        if [[ $tag != q4-stock-* ]];then unlink "$tag.f32";fi
    fi
    if [[ $tag == *-fine ]];then suffix=-fine
    elif [[ $tag == *-boundary ]];then suffix=-boundary
    elif [[ $tag == *-mix* ]];then suffix=-mix
    else suffix='';fi
    cmp "$O/checks/$tag.requests" "$O/checks/q4-stock-chat$suffix.requests"
    if [[ $name == p33-chat-fine ]];then O="$O/wide" bash "$S/wide33.sh" q2;fi
done
for tag in q4-stock-chat{,-mix,-boundary,-fine};do unlink "$tag.f32";done
O="$O/wide" bash "$S/wide33.sh" lfm3 lfm25 ministral q4 k4 k5 q8 q9 gemma
flock -u 9
python3 "$S/check_api.py" q4-stock q4-p33
flock -n 9
O="$O/wide" bash "$S/wide33.sh" llama1 smol3
O="$O/extra" bash "$S/extra33.sh"
bash "$S/probe.sh" >"$O/driver/after.txt"
bash "$S/repeat33.sh"
bash "$S/probe.sh" >"$O/repeat/driver/after.txt"
flock -u 9
python3 "$S/verify.py"
python3 "$S/test_verify.py"
python3 "$S/report.py"
