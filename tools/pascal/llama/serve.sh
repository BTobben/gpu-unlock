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
lang=${PASCAL_LANGUAGE:-auto}
port=${PASCAL_PORT:-8080}
predictor=${PASCAL_PREDICTOR13:-index}
case "$predictor" in
  joint|single|duo|packed|index|reuse|legacy) ;;
  *) echo "Kies joint, single, duo, packed, index, reuse of legacy." >&2;exit 2;;
esac
profile=${PASCAL_PROFILE12:-focus}
case "$profile" in
  focus) cache=mixed; attention=focus;;
  balanced) cache=mixed; attention=balanced;;
  fast) cache=mixed; attention=fast;;
  dense) cache=mixed; attention=full;;
  fp16) cache=full; attention=full;;
  *) echo "Kies focus, balanced, fast, dense of fp16." >&2;exit 2;;
esac
kv=f16
gate=${PASCAL_GATE:-1}
[[ "$gate" =~ ^[01]$ ]] || exit 2
ram=${PASCAL_RAM_MIB:-1280}
[[ "$ram" =~ ^(0|1280)$ ]] || exit 2
key=${PASCAL_KEY_FILE:-}
for x in ${!PASCAL_@};do unset "$x";done
[[ "$lang" =~ ^(nl|en|de|fr|es|auto)$ && "$port" =~ ^[0-9]{1,5}$ && "$kv" =~ ^(f16|q8_0)$ ]] || exit 2
(( 10#$port >= 1024 && 10#$port <= 65535 )) || exit 2
if [[ ! -f .runtime-b13525 || ! -x "$B/llama-server" || ! -s "$C/libcudart.so.12" ]];then
    bash -eu "$S/runtime.sh"
    touch .runtime-b13525
fi
export LD_LIBRARY_PATH="$B:$C"
ln -sf "$B/libggml-cuda.so" libggml-cuda.so
ln -sf "$B/libggml-cpu-ivybridge.so" libggml-cpu-ivybridge.so
for file in pascal-server13 index10;do
    if ! cmp -s "$O/linux-x64/$file" "$file";then install -m755 "$O/linux-x64/$file" "$file";fi
done
python3 "$S/fetch.py" 7B-Q40
export PASCAL_MODE13="$predictor"
if [[ "$predictor" == packed ]];then export PASCAL_PACK13=1;fi
if [[ "$predictor" != index && "$predictor" != reuse && "$predictor" != legacy ]];then
    python3 "$S/fetch.py" draft13
    export PASCAL_DRAFT13="$PWD/models/draft13/qwen2.5-0.5b-instruct-q4_0.gguf"
fi
if [[ "$predictor" != single && "$predictor" != legacy ]];then export PASCAL_COLUMNS13=1;fi
if ! sha256sum -c --status "$S/index.sha256";then
    bash "$S/corpus.sh"
fi
if [[ "$gate" = 1 ]];then export PASCAL_GATE=1;fi
export PASCAL_KV12="$cache" PASCAL_ATTN12="$attention"
export PASCAL_REUSE="$O/reuse.txt" PASCAL_TABLE="$O/phase6.txt" PASCAL_GQA_TABLE="$O/fast.txt" PASCAL_PROFILE="$O/profile.txt"
export PASCAL_FUSE=1 PASCAL_HEAD=7 PASCAL_MULTI=1 PASCAL_LANGUAGE="$lang"
case "${1:-start}" in
  prepare) exit 0;;
  start) ;;
  *) echo "bash serve.sh [start|prepare]" >&2;exit 2;;
esac
opt=()
if [[ -n "$key" ]];then [[ "$key" == /* && -s "$key" ]] || exit 2;opt=(--api-key-file "$key");fi
files=(models/7B-Q40/*.gguf)
exec ./pascal-server13 --offline -m "${files[0]}" --host 127.0.0.1 --port "$port" --alias pascal-qwen \
    --no-ui --cors-origins localhost --no-context-shift -np 1 -c 16640 -ngl 99 -b 128 -ub 128 -t 8 -fa on \
    -ctk "$kv" -ctv "$kv" --cache-ram "$ram" --ctx-checkpoints 0 --fit off --temp 0 --seed 61 --no-warmup \
    --spec-type ngram-simple --spec-ngram-simple-size-m 3 "${opt[@]}"
