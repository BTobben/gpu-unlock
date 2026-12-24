#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
here="$(cd "$(dirname "$0")" && pwd)"
export F="$(dirname "$here")"
export O="$PWD" V=""
export R="$(realpath "${PASCAL_DIR:?Set PASCAL_DIR to the local runtime}")"
export H="$(realpath "${PASCAL_EXTRA_MODELS:?Set PASCAL_EXTRA_MODELS to the local GGUF directory}")"
export B="$R/llama-b13525" C="$R/cudart-llama-b13525-bin-ubuntu-cuda-12.8-x64"
export LD_LIBRARY_PATH="$B:$C" XDG_CACHE_HOME="$R/cache" CUDA_CACHE_PATH="$R/cache"
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME LD_PRELOAD GGML_BACKEND_PATH PYTHONOPTIMIZE LLAMA_API_KEY PASCAL_KEY_FILE
python3 -I -B "$F/src/runtime44.py" "$R"
test "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = 'NVIDIA GeForce GTX 1070'
export PASCAL_RESULT_DIR="$(mktemp -d "$PWD/validation44.XXXXXXXX")"
echo "Measurements in $PASCAL_RESULT_DIR"
cd "$PASCAL_RESULT_DIR"
bash "$F/src/prefix.sh"
python3 -u "$here/retest.py" "$@"
