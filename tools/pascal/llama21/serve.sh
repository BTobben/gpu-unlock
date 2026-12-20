#!/usr/bin/env bash
set -eu
model=${1:-q4}
profile=${2:-stock}
[[ $# -le 2 && "$model" =~ ^(q4|q9)$ && "$profile" =~ ^(stock|plus|new)$ ]] || { echo "bash serve.sh q4|q9 [stock|plus|new]" >&2;exit 2; }
[[ "$profile" != plus || "$model" == q4 ]] || exit 2
ctx=${PASCAL_CONTEXT:-16640}
[[ "$ctx" = 16640 || ( "$model" == q4 && "$ctx" = 17408 ) ]] || exit 2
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
    if [[ "$model" == q9 ]];then
        plugins=./pascal9.so
    elif [[ "$profile" == plus ]];then
        plugins=./pascal20.so
    else
        plugins=./extra4.so:./pascal20.so
    fi
    plugins+=":./pick20.so:./graphs.so"
    export MODEL20="$model" MODE20="$profile" LD_PRELOAD="$plugins"
fi
exec "$B/llama-server" --offline -m "$model_path" --host 127.0.0.1 --port "$port" --alias "$model" --no-ui \
    --cors-origins localhost --no-context-shift -np 1 -c "$ctx" -ngl 99 -b 128 -ub 128 -t 8 -fa on \
    -ctk f16 -ctv f16 --cache-ram 0 --ctx-checkpoints 3 --fit off --temp 0 --seed 61 --no-warmup --reasoning off "${extra[@]}"
