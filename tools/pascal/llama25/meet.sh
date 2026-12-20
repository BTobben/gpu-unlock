#!/usr/bin/env bash
# Reproduce independently. No in-place changes to a previous run.
set -eu
source "$(dirname "$0")/runtime.sh"
export O="$(mktemp -d "$PWD/results25.XXXXXXXX")"
mkdir -p "$O"/{raw,checks,driver}
cp -r "$here"/{reference,src,linux-x64,serve.sh,runtime.sh} "$O/"
export S="$O/src"
echo "Meetresultaten in $O"
tmp="$(mktemp -d "$PWD/scratch25.XXXXXXXX")"
cleanup() {
  cd /
  python3 - "$tmp" <<'PY'
from pathlib import Path
import sys,shutil
p=Path(sys.argv[1])
assert p.is_absolute() and p.name.startswith('scratch25.') and not p.is_symlink()
shutil.rmtree(p)
PY
}
trap cleanup EXIT
trap 'exit 130' INT TERM
cd "$tmp"
(( $(df -B1 --output=avail . | tail -1) >= 16000000000 )) || exit 1
cp "$here/linux-x64/"*.so "$here/linux-x64/tokenize22" "$here/linux-x64/micro25" .
chmod +x tokenize22 micro25
bash "$S/prefix.sh"
python3 "$S/weights.py" q4 q2 lfm3 gemma ministral
python3 "$S/test_bpe23.py" > "$O/checks/tokenizer.txt"
bash "$S/probe.sh" >"$O/driver/before.txt"
for base in q4-stock-chat q4-p25-chat q4-p25-chat-core;do
    python3 "$S/run.py" "$base"
    python3 "$S/trace.py" "$base"
    cmp "$O/checks/$base.requests" "$O/reference/phase22.requests"
    if [[ "$base" != q4-stock-chat ]];then unlink "$base.f32";fi
done
unlink q4-stock-chat.f32
for tag in q4-stock-chat-sse-clean \
           q4-p24-chat-lite-sse-clean q4-p24-chat-sse-clean q4-p25-chat-sse-clean q4-p25-chat-core-sse-clean q4-p25-chat-core-repeat-sse-clean q4-p25-chat-repeat-sse-clean q4-p24-chat-repeat-sse-clean q4-p24-chat-lite-repeat-sse-clean q4-stock-chat-repeat-sse-clean;do
    python3 "$S/run.py" "$tag"
    cmp "$O/checks/$tag.requests" "$O/reference/phase22.requests"
done
bash "$S/check-boundaries.sh"
./micro25 > "$O/checks/micro.csv"
bash "$S/wide.sh" q2-stock-chat-wide q2-p25-chat-wide q2-stock-chat-wide-sse-clean q2-p25-chat-wide-sse-clean lfm3-stock-chat-wide-sse-clean gemma-stock-chat-wide-sse-clean ministral-stock-chat-wide-sse-clean \
    lfm3-stock-chat-wide-long-sse-clean q4-stock-chat-wide q4-p25-chat-wide
flock -u 9
python3 "$S/check_api.py" q4-stock q4-p25 q4-p25core
bash "$S/probe.sh" >"$O/driver/after.txt"
python3 "$S/verify.py"
python3 "$S/test_verify.py"
python3 "$S/report.py"
python3 "$S/brief25.py"
