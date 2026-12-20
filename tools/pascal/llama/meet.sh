#!/bin/bash
# Linux on the measured single GTX 1070. Run in a new private directory.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
export S="$here/src" PYTHONDONTWRITEBYTECODE=1
if [[ $# -lt 1 ]]; then echo 'Gebruik bash meet.sh NIEUWE_MAP [7B-Q4 7B-Q5 ...]';exit 2;fi
test "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = 'NVIDIA GeForce GTX 1070'
mkdir -- "$1"
cd -- "$1";shift
export O="$PWD/results"
mkdir "$O"
tmp="$(mktemp -d "$PWD/runtime.XXXXXXXX")"
cd "$tmp"
export B="$PWD/llama-b13525" C="$PWD/cudart-llama-b13525-bin-ubuntu-cuda-12.8-x64" CUDA_CACHE_PATH="$PWD/cache"
python3 -c 'import shutil; assert __debug__ and shutil.disk_usage(".").free>16000000000'
mkdir cache
(cd "$here/linux-x64" && sha256sum -c SHA256SUMS)
cp "$here"/linux-x64/{stock,phase4,phase4-completion,phase5,phase5-completion,tune} .
chmod u+x stock phase4 phase4-completion phase5 phase5-completion tune
bash -e "$S/runtime.sh"
export LD_LIBRARY_PATH="$B:$C"
ln -s "$B/libggml-cuda.so" "$B/libggml-cpu-ivybridge.so" .
if [[ $# == 0 ]];then set -- 7B-Q5 7B-Q4 Mistral-Q4 Mistral-Q5 7B-Q8 7B-Q40 DeepSeek-Q4 DeepSeek-Q5 7B-Q3 7B-IQ4;fi
for k in "$@"; do
    python3 "$S/queue.py" fetch "$k"
    bash "$S/runmodel.sh" "$k"
    python3 "$S/queue.py" clear "$k"
done
cd ..
python3 - "$tmp" <<'PY'
from pathlib import Path
import shutil,sys
p=Path(sys.argv[1])
assert p.parent==Path.cwd() and p.name.startswith('runtime.') and (p/'gpu.lock').is_file()
shutil.rmtree(p)
PY
echo "Klaar. Meetgegevens in $O"
