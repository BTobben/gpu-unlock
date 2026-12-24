# Sourced by the launcher and the benchmark. Always keep previous phase files intact.
set -euo pipefail
umask 077
ulimit -c 0
unset GGML_BACKEND_PATH PYTHONPATH PYTHONHOME SHORT44 LD_PRELOAD P33_CLOCK P33_NO_PACK SWITCH33 SCORES33 P31_HOST_ONLY P22_NATIVE PYTHONOPTIMIZE MICRO14 TRACE14 PASCAL14 TRACE20 MODEL20 MODE20 CUDA_LAUNCH_BLOCKING CUDA_DEVICE_MAX_CONNECTIONS
for x in ${!LLAMA_ARG_@} ${!GGML_CUDA_@};do unset "$x";done
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export S="$here/src" PYTHONDONTWRITEBYTECODE=1
default="$here/../fase10-runtime"
if [[ "$(basename "$(dirname "$here")")" == outputs && -d "$here/../../work" ]];then default="$here/../../work/fase10-runtime";fi
export R="$(realpath -m "${PASCAL_DIR:-$default}")"
(cd "$here/linux-x64";sha256sum -c SHA256SUMS --status)
[[ "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = 'NVIDIA GeForce GTX 1070' ]] || { echo "Alleen getest met één GTX 1070." >&2;exit 1; }
mkdir -p "$R/cache"
exec 9>>"$R/.server.lock"
flock -n 9 || { echo "De runtime is al in gebruik." >&2;exit 1; }
export B="$R/llama-b13525" C="$R/cudart-llama-b13525-bin-ubuntu-cuda-12.8-x64" V=""
if [[ ! -e "$B" && ! -e "$C" ]];then
    (cd "$R";bash -eu "$S/runtime.sh";touch .runtime-b13525)
fi
[[ -x "$B/llama-server" && -s "$C/libcudart.so.12" ]] || { echo "Onvolledige runtime b13525." >&2;exit 1; }
python3 -I -B "$S/runtime44.py" "$R"
export XDG_CACHE_HOME="$R/cache" CUDA_CACHE_PATH="$R/cache" LD_LIBRARY_PATH="$B:$C"
