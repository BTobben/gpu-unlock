#!/usr/bin/env bash
# Reproduce independently. No in-place changes to a previous run.
set -eu
source "$(dirname "$0")/runtime.sh"
export O="$(mktemp -d "$PWD/results24.XXXXXXXX")"
mkdir -p "$O"/{raw,checks,driver}
cp -r "$here"/{reference,src,linux-x64,serve.sh,runtime.sh} "$O/"
export S="$O/src"
echo "Meetresultaten in $O"
tmp="$(mktemp -d "$PWD/scratch24.XXXXXXXX")"
cleanup() {
  cd /
  python3 - "$tmp" <<'PY'
from pathlib import Path
import sys,shutil
p=Path(sys.argv[1])
assert p.is_absolute() and p.name.startswith('scratch24.') and not p.is_symlink()
shutil.rmtree(p)
PY
}
trap cleanup EXIT
trap 'exit 130' INT TERM
cd "$tmp"
(( $(df -B1 --output=avail . | tail -1) >= 14000000000 )) || exit 1
cp "$here/linux-x64/"*.so "$here/linux-x64/tokenize22" .
chmod +x tokenize22
bash "$S/prefix.sh"
python3 "$S/weights.py" q4
python3 "$S/test_bpe23.py" > "$O/checks/tokenizer.txt"
bash "$S/probe.sh" >"$O/driver/before.txt"
for base in q4-stock-chat q4-p24-chat q4-p24-chat-lite;do
    python3 "$S/run.py" "$base"
    python3 "$S/trace.py" "$base"
    cmp "$O/checks/$base.requests" "$O/reference/phase22.requests"
    if [[ "$base" != q4-stock-chat ]];then unlink "$base.f32";fi
done
unlink q4-stock-chat.f32
for tag in q4-stock-chat-sse-clean \
           q4-p23-chat-host-sse-clean q4-p23-chat-gpu-sse-clean q4-p24-chat-sse-clean q4-p24-chat-lite-sse-clean q4-p24-chat-lite-repeat-sse-clean q4-p24-chat-repeat-sse-clean q4-p23-chat-gpu-repeat-sse-clean q4-p23-chat-host-repeat-sse-clean q4-stock-chat-repeat-sse-clean;do
    python3 "$S/run.py" "$tag"
    cmp "$O/checks/$tag.requests" "$O/reference/phase22.requests"
done
bash "$S/check-boundaries.sh"
flock -u 9
python3 "$S/check_api.py" q4-stock q4-p23 q4-p23kort q4-p24 q4-p24licht
bash "$S/probe.sh" >"$O/driver/after.txt"
python3 "$S/verify.py"
python3 "$S/test_verify.py"
python3 "$S/report.py"
