#!/usr/bin/env bash
set -euo pipefail
umask 077
[[ "$#" -le 1 && "${1:-start}" =~ ^(start|prepare)$ ]] || { echo "bash serve.sh [start|prepare]" >&2;exit 2; }
if [[ "${1:-start}" = start ]];then
    [[ "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = 'NVIDIA GeForce GTX 1070' ]] || { echo "Deze build is getest voor één GTX 1070." >&2;exit 1; }
    (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) >= 6000 )) || { echo "Maak minstens 6000 MiB VRAM vrij voor deze server." >&2;exit 1; }
fi
ulimit -c 0
export O="$(cd "$(dirname "$0")" && pwd)"
export S="$O/src"
default="$O/../fase10-runtime"
if [[ "$(basename "$(dirname "$O")")" == outputs && -d "$O/../../work" ]];then default="$O/../../work/fase10-runtime";fi
dir=${PASCAL_DIR:-"$default"}
(cd "$O/linux-x64";sha256sum -c SHA256SUMS --status)
mkdir -p "$dir"
cd "$dir"
exec 9>.server.lock
flock -n 9 || { echo "Deze servermap is al in gebruik." >&2; exit 1; }
export B="$PWD/llama-b13525" C="$PWD/cudart-llama-b13525-bin-ubuntu-cuda-12.8-x64" V=""
export CUDA_CACHE_PATH="$PWD/cache" XDG_CACHE_HOME="$PWD/cache" PYTHONDONTWRITEBYTECODE=1
mkdir -p cache
for x in ${!LLAMA_ARG_@} ${!GGML_CUDA_@};do unset "$x";done
unset MICRO14 TRACE14 PASCAL14
profile=${PASCAL_MODE19:-stock}
case "$profile" in
    stock) program=llama-server;;
    pick) binary=server18;program=pascal-server18;;
    replay|hybrid|select) binary=server19;program=pascal-server19;;
    *) echo "Kies stock, pick, replay, hybrid of select." >&2;exit 2;;
esac
port=${PASCAL_PORT:-8080}
kv=f16
ram=${PASCAL_RAM_MIB:-0}
[[ "$ram" =~ ^(0|1280)$ ]] || exit 2
key=${PASCAL_KEY_FILE:-}
for x in ${!PASCAL_@};do unset "$x";done
[[ "$port" =~ ^[0-9]{1,5}$ && "$kv" =~ ^(f16|q8_0)$ ]] || exit 2
(( 10#$port >= 1024 && 10#$port <= 65535 )) || exit 2
if [[ ! -f .runtime-b13525 || ! -x "$B/llama-server" || ! -s "$C/libcudart.so.12" ]];then
    bash -eu "$S/runtime.sh"
    touch .runtime-b13525
fi
export LD_LIBRARY_PATH="$B:$C"
for lib in libggml-cuda.so libggml-cpu-ivybridge.so;do
    [[ -e "$lib" && "$lib" -ef "$B/$lib" ]] || ln -s "$B/$lib" "$lib"
done
if [[ "$profile" != stock ]] && ! cmp -s "$O/linux-x64/$binary" "$program";then
    install -m755 "$O/linux-x64/$binary" "$program"
fi
python3 "$S/fetch.py" 7B-Q40
if [[ "$profile" = stock ]];then
    command_path="$B/llama-server"
    extra=()
else
    command_path="./$program"
    export PASCAL_ATT15=1
    python3 "$S/fetch.py" draft13
    case "$profile" in
        pick|replay) export PASCAL_MODE16=single;;
        hybrid|select) export PASCAL_MODE16="$profile";;
    esac
    if [[ "$profile" != select ]];then export PASCAL_PICK18=1;fi
    if [[ "$profile" = replay ]];then export PASCAL_REPLAY19=1;fi
    export MICRO14=1
    export PASCAL_DRAFT16="$PWD/models/draft13/qwen2.5-0.5b-instruct-q4_0.gguf"
    extra=(--spec-type ngram-simple --spec-ngram-simple-size-m 3)
fi
case "${1:-start}" in
  prepare) exit 0;;
  start) ;;
  *) echo "bash serve.sh [start|prepare]" >&2;exit 2;;
esac
opt=()
if [[ -n "$key" ]];then [[ "$key" == /* && -s "$key" ]] || exit 2;opt=(--api-key-file "$key");fi
files=(models/7B-Q40/qwen2.5-7b-instruct-q4_0-00001-of-00002.gguf)
exec "$command_path" --offline -m "${files[0]}" --host 127.0.0.1 --port "$port" --alias pascal-qwen \
    --no-ui --cors-origins localhost --no-context-shift -np 1 -c 16640 -ngl 99 -b 128 -ub 128 -t 8 -fa on \
    -ctk "$kv" -ctv "$kv" --cache-ram "$ram" --ctx-checkpoints 0 --fit off --temp 0 --seed 61 --no-warmup \
    "${extra[@]}" "${opt[@]}"
