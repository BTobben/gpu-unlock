#!/usr/bin/env bash
# Independent run. Do not mix existing results with new telemetry.
set -eu
source "$(dirname "$0")/runtime.sh"
export O="$(mktemp -d "$PWD/results28.XXXXXXXX")"
mkdir -p "$O"/{raw,checks,driver}
cp -r "$here"/{reference,src,linux-x64,serve.sh,runtime.sh} "$O/"
export S="$O/src"
echo "Meetresultaten in $O"
tmp="$(mktemp -d "$PWD/scratch28.XXXXXXXX")"
cleanup() {
  cd /
  python3 - "$tmp" <<'PY'
from pathlib import Path
import sys,shutil
p=Path(sys.argv[1])
assert p.is_absolute() and p.name.startswith('scratch28.') and not p.is_symlink()
shutil.rmtree(p)
PY
}
trap cleanup EXIT
trap 'exit 130' INT TERM
cd "$tmp"
(( $(df -B1 --output=avail . | tail -1) >= 12000000000 )) || exit 1
cp "$here/linux-x64/"*.so "$here/linux-x64/tokenize22" "$here/linux-x64/micro28" .
chmod +x tokenize22 micro28
bash "$S/prefix.sh"
python3 "$S/weights.py" q4
python3 "$S/test_bpe23.py" > "$O/checks/tokenizer.txt"
bash "$S/probe.sh" >"$O/driver/before.txt"
for name in stock-chat stock-chat-sse-clean p27-chat-sse-clean stock-chat-boundary \
            stock-chat-mix p27-chat-mix stock-chat-mix-sse-clean p27-chat-mix-sse-clean \
            p28-chat p28-chat-mix p28-chat-boundary p28-chat-sse-clean p28-chat-mix-sse-clean \
            p28-chat-repeat-sse-clean p27-chat-repeat-sse-clean stock-chat-repeat-sse-clean p27-chat;do
    tag="q4-$name"
    python3 "$S/run.py" "$tag"
    if [[ $tag != *-clean ]];then
        python3 "$S/trace.py" "$tag"
        if [[ $tag != q4-stock-* ]];then unlink "$tag.f32";fi
    fi
    if [[ $tag == *-boundary ]];then cmp "$O/checks/$tag.requests" "$O/checks/q4-stock-chat-boundary.requests"
    elif [[ $tag == *-mix* ]];then cmp "$O/checks/$tag.requests" "$O/checks/q4-stock-chat-mix.requests"
    else cmp "$O/checks/$tag.requests" "$O/reference/phase22.requests";fi
    if [[ $tag == q4-stock-chat-boundary ]];then python3 "$S/bench28.py";fi
done
flock -u 9
python3 "$S/check_api.py" q4-stock q4-p28
bash "$S/probe.sh" >"$O/driver/after.txt"
python3 "$S/verify.py"
python3 "$S/test_verify.py"
python3 "$S/report.py"
