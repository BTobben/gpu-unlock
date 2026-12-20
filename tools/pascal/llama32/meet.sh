#!/usr/bin/env bash
# Independent run. Do not mix existing results with new telemetry.
set -eu
source "$(dirname "$0")/runtime.sh"
export O="$(mktemp -d "$PWD/results32.XXXXXXXX")"
mkdir -p "$O"/{raw,checks,driver}
cp -r "$here"/{reference,src,linux-x64,serve.sh,runtime.sh} "$O/"
export S="$O/src"
echo "Meetresultaten in $O"
tmp="$(mktemp -d "$PWD/scratch32.XXXXXXXX")"
cleanup() {
  cd /
  python3 - "$tmp" <<'PY'
from pathlib import Path
import sys,shutil
p=Path(sys.argv[1])
assert p.is_absolute() and p.name.startswith('scratch32.') and not p.is_symlink()
shutil.rmtree(p)
PY
}
trap cleanup EXIT
trap 'exit 130' INT TERM
model_dir="$(realpath -m "${PASCAL_MODEL_DIR:-$R}")"
mkdir -p "$model_dir/weights"
cd "$tmp"
ln -s "$model_dir/weights" weights
(( $(df -B1 --output=avail . | tail -1) >= 14000000000 )) || exit 1
cp "$here/linux-x64/"*.so "$here/linux-x64/tokenize22" .
chmod +x tokenize22
bash "$S/prefix.sh"
python3 "$S/weights.py" q4
python3 "$S/test_bpe23.py" > "$O/checks/tokenizer.txt"
bash "$S/probe.sh" >"$O/driver/before.txt"
for part in micro head;do
    mkdir -p "$O/$part"/{checks,driver}
    if [[ $part == micro ]];then
        cp "$here/linux-x64/micro32" .
        chmod +x micro32
        O="$O/$part" python3 "$S/bench32.py"
    else
        cp "$here/linux-x64/head32" .
        chmod +x head32
        O="$O/$part" python3 "$S/bench-head32.py"
    fi
done
for name in stock-chat p31-chat stock-chat-mix p31-chat-mix stock-chat-boundary p31-chat-boundary stock-chat-fine \
            stock-chat-sse-clean p31-chat-sse-clean p32-chat p31-chat-fine p32-chat-mix p32-chat-boundary p32-chat-fine \
            p32-chat-sse-clean p32-chat-mix-sse-clean p31-chat-mix-sse-clean stock-chat-mix-sse-clean \
            p31-chat-repeat-sse-clean p32-chat-repeat-sse-clean stock-chat-repeat-sse-clean;do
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
done
flock -u 9
python3 "$S/check_api.py" q4-stock q4-p32
bash "$S/probe.sh" >"$O/driver/after.txt"
python3 "$S/verify.py"
python3 "$S/test_verify.py"
python3 "$S/report.py"
