#!/usr/bin/env bash
# Reproduce independently. No in-place changes to a previous run.
set -eu
source "$(dirname "$0")/runtime.sh"
export O="$(mktemp -d "$PWD/results22.XXXXXXXX")"
mkdir -p "$O"/{raw,checks,driver}
cp -r "$here"/{reference,src,linux-x64,serve.sh,runtime.sh} "$O/"
export S="$O/src"
echo "Meetresultaten in $O"
tmp="$(mktemp -d "$PWD/scratch22.XXXXXXXX")"
cleanup() {
  cd /
  python3 - "$tmp" <<'PY'
from pathlib import Path
import sys,shutil
p=Path(sys.argv[1])
assert p.is_absolute() and p.name.startswith('scratch22.') and not p.is_symlink()
shutil.rmtree(p)
PY
}
trap cleanup EXIT
trap 'exit 130' INT TERM
cd "$tmp"
(( $(df -B1 --output=avail . | tail -1) >= 21000000000 )) || exit 1
cp "$here/linux-x64/"*.so "$here/linux-x64/tokenize22" .
chmod +x tokenize22
bash "$S/prefix.sh"
python3 "$S/weights.py" q4 q9
bash "$S/probe.sh" >"$O/driver/before.txt"
for model in q4 q9;do
    base="$model-stock-chat"
    opt="$model-p22-chat"
    python3 "$S/run.py" "$base" "$opt"
    python3 "$S/trace.py" "$base" "$opt"
    cmp "$O/checks/$opt.requests" "$O/checks/$base.requests"
    unlink "$opt.f32"
    unlink "$base.f32"
    for profile in stock p21 p22;do
        tag="$model-$profile-chat-clean"
        python3 "$S/run.py" "$tag"
        cmp "$O/checks/$tag.requests" "$O/checks/$base.requests"
    done
done
for tag in q4-p22-chat-repeat-clean q4-p21-chat-repeat-clean;do
    python3 "$S/run.py" "$tag"
    cmp "$O/checks/$tag.requests" "$O/checks/q4-stock-chat.requests"
done
# The launcher takes this lock itself.
flock -u 9
python3 "$S/check_api.py" q4-stock q4-p22 q9-stock q9-p22
bash "$S/probe.sh" >"$O/driver/after.txt"
python3 "$S/verify.py"
python3 "$S/test_verify.py"
python3 "$S/report.py"
