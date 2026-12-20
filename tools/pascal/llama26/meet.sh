#!/usr/bin/env bash
# Independent run. Do not mix existing results with new telemetry.
set -eu
source "$(dirname "$0")/runtime.sh"
export O="$(mktemp -d "$PWD/results26.XXXXXXXX")"
mkdir -p "$O"/{raw,checks,driver}
cp -r "$here"/{reference,src,linux-x64,serve.sh,runtime.sh} "$O/"
export S="$O/src"
echo "Meetresultaten in $O"
tmp="$(mktemp -d "$PWD/scratch26.XXXXXXXX")"
cleanup() {
  cd /
  python3 - "$tmp" <<'PY'
from pathlib import Path
import sys,shutil
p=Path(sys.argv[1])
assert p.is_absolute() and p.name.startswith('scratch26.') and not p.is_symlink()
shutil.rmtree(p)
PY
}
trap cleanup EXIT
trap 'exit 130' INT TERM
cd "$tmp"
(( $(df -B1 --output=avail . | tail -1) >= 12000000000 )) || exit 1
cp "$here/linux-x64/"*.so "$here/linux-x64/tokenize22" "$here/linux-x64/micro26" .
chmod +x tokenize22 micro26
bash "$S/prefix.sh"
python3 "$S/weights.py" q4
python3 "$S/test_bpe23.py" > "$O/checks/tokenizer.txt"
bash "$S/probe.sh" >"$O/driver/before.txt"
for tag in q4-stock-chat q4-stock-chat-sse-clean q4-p25-chat-sse-clean \
           q4-p26-chat q4-p26-chat-sse-clean q4-p26-chat-cache q4-p26-chat-cache-sse-clean \
           q4-p26-chat-cache-repeat-sse-clean q4-p26-chat-repeat-sse-clean \
           q4-p25-chat-repeat-sse-clean q4-stock-chat-repeat-sse-clean;do
    python3 "$S/run.py" "$tag"
    cmp "$O/checks/$tag.requests" "$O/reference/phase22.requests"
    if [[ $tag != *-clean ]];then
        python3 "$S/trace.py" "$tag"
        if [[ $tag != q4-stock-chat ]];then unlink "$tag.f32";fi
    fi
    if [[ $tag == q4-p26-chat-cache-sse-clean ]];then
        ./micro26 >"$O/checks/micro.csv"
    fi
done
bash "$S/check-boundaries.sh"
flock -u 9
python3 "$S/check_api.py" q4-stock q4-p26 q4-p26cache
bash "$S/probe.sh" >"$O/driver/after.txt"
flock -n 9
bash "$S/plus26.sh"
flock -u 9
python3 "$S/check_api.py" q4-p26plus
bash "$S/probe.sh" >"$O/driver/after-plus.txt"
python3 "$S/verify.py"
python3 "$S/test_verify.py"
python3 "$S/report.py"
