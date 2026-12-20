#!/usr/bin/env bash
# Start from an empty scratch directory and keep only the small raw records.
set -eu
source "$(dirname "$0")/runtime.sh"
export O="$(mktemp -d "$PWD/results20.XXXXXXXX")"
mkdir -p "$O"/{raw,checks,driver}
cp -r "$here"/{reference19,src,linux-x64} "$O/"
export S="$O/src"
echo "Meetresultaten in $O"
tmp="$(mktemp -d "$PWD/scratch20.XXXXXXXX")"
cleanup() {
  cd /
  python3 - "$tmp" <<'PY'
from pathlib import Path
import sys,shutil
p=Path(sys.argv[1])
assert p.is_absolute() and p.name.startswith('scratch20.') and not p.is_symlink()
shutil.rmtree(p)
PY
}
trap cleanup EXIT
trap 'exit 130' INT TERM
cd "$tmp"
(( $(df -B1 --output=avail . | tail -1) >= 21000000000 )) || exit 1
cp "$here/linux-x64/"*.so .
bash "$S/prefix.sh"
python3 "$S/weights.py" q4 gemma
bash "$S/probe.sh" >"$O/driver/before.txt"
for profile in stock pack plus;do
  for model in q4 gemma;do
    tag="$model-$profile"
    python3 "$S/run.py" "$tag"
    python3 "$S/trace.py" "$tag"
    cmp "$O/checks/$tag.requests" "$O/checks/$model-stock.requests"
    if [[ "$profile" != stock ]];then unlink "$tag.f32";fi
  done
done
for tag in gemma-stock q4-stock q4-pack gemma-pack q4-plus gemma-plus;do
   python3 "$S/run.py" "$tag-clean"
   cmp "$O/checks/$tag-clean.requests" "$O/checks/$tag.requests"
done
bash "$S/probe.sh" >"$O/driver/after.txt"
python3 "$S/verify.py"
python3 "$S/report.py"
