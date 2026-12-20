#!/bin/bash
# New, private, single-use workspace. Only the results are retained on success.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
export S="$here/src" PYTHONDONTWRITEBYTECODE=1
if [[ $# != 1 ]]; then echo 'Gebruik bash meet.sh NIEUWE_MAP'; exit 2; fi
test "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = 'NVIDIA GeForce GTX 1070'
mkdir -- "$1"
cd -- "$1"
export O="$PWD/results"
mkdir "$O" "$O/7B-Q4" "$O/7B-Q5"
tmp="$(mktemp -d "$PWD/runtime.XXXXXXXX")"
cd "$tmp"
export B="$PWD/llama-b13525" C="$PWD/cudart-llama-b13525-bin-ubuntu-cuda-12.8-x64" CUDA_CACHE_PATH="$PWD/cache"
python3 -c 'import shutil; assert shutil.disk_usage(".").free>11000000000'
mkdir cache
(cd "$here/linux-x64" && sha256sum -c SHA256SUMS)
cp "$here"/linux-x64/{reference,phase3,experiment,pascal-completion,tune,bandwidth} .
chmod u+x reference phase3 experiment pascal-completion tune bandwidth
bash -e "$S/runtime.sh"
export LD_LIBRARY_PATH="$B:$C"
ln -s "$B/libggml-cuda.so" "$B/libggml-cpu-ivybridge.so" .
for key in 7B-Q4 7B-Q5;do
    cp "$here/$key/phase3.txt" "$O/$key/"
    python3 "$S/fetch.py" "$key"
    test "$(python3 "$S/placement.py" "$key")" = 99 || { echo 'Te weinig vrije VRAM voor 29 lagen.'; exit 1; }
    python3 "$S/execute.py" "$key"
    python3 "$S/profile.py" "$key" stock actual3 phase3 tune phase4 validate
    python3 "$S/bench.py" "$key" primary
    python3 "$S/bench.py" "$key" long
    python3 "$S/generate.py" "$key"
    python3 "$S/summary.py" "$O" "$key"
    python3 "$S/clean.py" "$key"
done
python3 "$S/stream.py" stream
python3 "$S/summary.py" "$O"
python3 "$S/stats.py" "$O"
cd ..
python3 - "$tmp" <<'PY'
from pathlib import Path
import shutil,sys
p=Path(sys.argv[1])
assert p.parent==Path.cwd() and p.name.startswith('runtime.') and (p/'gpu.lock').is_file()
shutil.rmtree(p)
PY
echo "Klaar. Meetgegevens in $O"
