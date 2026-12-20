#!/usr/bin/env bash
set -eu
model=${1:-q4}
profile=${2:-stock}
[[ $# -le 2 && "$model" == q4 && "$profile" =~ ^(stock|p22|p23|p23kort|p24|p24licht)$ ]] || { echo "bash serve.sh q4 [stock|p22|p23|p23kort|p24|p24licht]" >&2;exit 2; }
ctx=17408
source "$(dirname "$0")/runtime.sh"
port=${PASCAL_PORT:-8080}
[[ "$port" =~ ^[0-9]{4,5}$ ]] && (( 10#$port >= 1024 && 10#$port <= 65535 )) || exit 2
key=${PASCAL_KEY_FILE:-}
extra=()
if [[ -n "$key" ]];then [[ "$key" == /* && -s "$key" ]] || exit 2;extra+=(--api-key-file "$key");fi
cd "${PASCAL_MODEL_DIR:-$R}"
python3 "$S/weights.py" "$model"
name=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["name"])' "$S/modern.json" "$model")
(( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) >= 6000 )) || { echo "Minimaal 6000 MiB vrij VRAM nodig." >&2;exit 1; }
model_path="$PWD/weights/$name"
if [[ "$profile" != stock ]];then
    cd "$here/linux-x64"
    plugins=./server22.so:./bpe22.so
    if [[ "$profile" == p23 || "$profile" == p23kort ]];then
        plugins=./server23.so:./bpe23.so
        if [[ "$profile" == p23kort ]];then plugins="./prefix23.so:$plugins";fi
    fi
    if [[ "$profile" == p24 ]];then plugins=./prefix23.so:./attention24.so:./server24.so:./bpe23.so;fi
    if [[ "$profile" == p24licht ]];then plugins=./attention24lite.so:./server24.so:./bpe23.so;fi
    plugins+=":./extra4.so:./q4phase22.so:./pick20.so:./graphs.so"
    export MODEL20="$model" MODE20=new LD_PRELOAD="$plugins"
fi
exec "$B/llama-server" --offline -m "$model_path" --host 127.0.0.1 --port "$port" --alias "$model" --no-ui \
    --cors-origins localhost --no-context-shift -np 1 -c "$ctx" -ngl 99 -b 128 -ub 128 -t 8 -fa on \
    -ctk f16 -ctv f16 --cache-ram 0 --ctx-checkpoints 3 --fit off --temp 0 --seed 61 --no-warmup --reasoning off "${extra[@]}"
