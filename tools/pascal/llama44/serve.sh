#!/usr/bin/env bash
set -eu
model=${1:-q4}
profile=${2:-stock}
[[ $# -le 2 ]] || exit 2
case "$model/$profile" in
    q4/stock|q4/p41|q4/p43|q4/p44) ;;
    *) echo "Gebruik q4 met stock, p41, p43 of p44." >&2;exit 2 ;;
esac
ctx=17408
port=${PASCAL_PORT:-8080}
[[ "$port" =~ ^[0-9]{4,5}$ ]] && (( 10#$port >= 1024 && 10#$port <= 65535 )) || exit 2
if [[ ! -v PASCAL_KEY_FILE && ( -v LLAMA_API_KEY || -v LLAMA_ARG_API_KEY_FILE ) ]];then
    echo "Gebruik PASCAL_KEY_FILE om de toegangssleutels in te stellen." >&2
    exit 2
fi
if [[ -v PASCAL_KEY_FILE ]];then
    [[ "$PASCAL_KEY_FILE" == /* && -f "$PASCAL_KEY_FILE" && -r "$PASCAL_KEY_FILE" && -s "$PASCAL_KEY_FILE" ]] || exit 2
    unset LLAMA_API_KEY
fi
source "$(dirname "$0")/runtime.sh"
cd "${PASCAL_MODEL_DIR:-$R}"
python3 -I -B "$S/weights.py" "$model"
name=$(python3 -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["name"])' "$S/modern.json" "$model")
(( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) >= 6000 )) || { echo "Minimaal 6000 MiB vrij VRAM nodig." >&2;exit 1; }
model_path="$PWD/weights/$name"

cd "$here/linux-x64"
plugins=""
if [[ $profile != stock ]]; then
    plugins=$(python3 -E -s -B "$S/profile44.py" "$model" "$profile")
    [[ -n "$plugins" ]] || exit 1
    export MODEL20="$model" MODE20=new
fi
exec python3 -I -B "$S/launch44.py" "$plugins" "$B/llama-server" --offline -m "$model_path" --host 127.0.0.1 --port "$port" --alias "$model" --no-ui \
    --cors-origins localhost --no-context-shift -np 1 -c "$ctx" -ngl 99 -b 128 -ub 128 -t 8 -fa on \
    -ctk f16 -ctv f16 --cache-ram 0 --ctx-checkpoints 3 --fit off --temp 0 --seed 61 --no-warmup --reasoning off
