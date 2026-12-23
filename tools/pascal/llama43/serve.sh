#!/usr/bin/env bash
set -eu
model=${1:-q4}
profile=${2:-stock}
if [[ $profile == p30 ]];then
    echo "Let op: p30 gaf na bewerkingen en contextuitbreiding een afwijkend token. Alleen voor vergelijking." >&2
fi
[[ $# -le 2 ]] || exit 2
case "$model/$profile" in
    q4/p43|q4/p42|q4/weights42|q4/p41|q4/tail41|q4/p40|q4/core40|q4/p39|q7/p39) ;;
    q4/p38|q7/p38|q9/p38|q7/mat38|q7/att38|q9/mat38|q9/att38) ;;
    q7/stock|q7/pack37|q7/p37|q9/p37|q4/p37|q4/lean37|q08/p37|q25/p37|lfm25/p37|lfm3/p37|k4/p37|k5/p37|q08/stock|q25/stock|q08/base|q25/base|q08/port|q25/port|lfm25/port|lfm3/port|q08/p36|q25/p36|lfm25/p36|lfm3/p36|k4/p36|k5/p36|k4/p35|k5/p35|q2/p34|q4/p34|k4/p34|k5/p34|q8/p34|q9/p34|gemma/p34|lfm25/p34|lfm3/p34|ministral/p34|llama1/p34|smol3/p34|q4/p33|q4/p32|q4/p31|q4/p30|q4/p29|q4/p28|q4/p27gpu|q4/p27|q4/p26|q4/p26cache|q4/p26plus|q4/stock|q4/p22|q4/p23|q4/p23kort|q4/p24|q4/p24licht|q4/p25|q4/p25core) ;;
    q2/portable|q4/portable|k4/portable|k5/portable|q8/portable|q9/portable|gemma/portable|lfm25/portable|lfm3/portable|ministral/portable|llama1/portable|smol3/portable) ;;
    k4/stock|k5/stock|q8/stock|q9/stock|lfm25/stock|q2/stock|q2/p25|lfm3/stock|gemma/stock|ministral/stock|llama1/stock|smol3/stock) ;;
    *) echo "Unsupported model/profile" >&2; exit 2 ;;
esac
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
if [[ $model == q7 ]];then model_path="$PWD/models/7B-Q40/$name";fi
if [[ $profile == p43 ]];then
    cd "$here/linux-x64"
    plugins=$(python3 "$S/profile43.py" "$model" "$profile")
    export MODEL20="$model" MODE20=new LD_PRELOAD="$plugins"
elif [[ $profile == p42 || $profile == weights42 ]];then
    cd "$here/linux-x64"
    plugins=$(python3 "$S/profile42.py" "$model" "$profile")
    export MODEL20="$model" MODE20=new LD_PRELOAD="$plugins"
elif [[ $profile == p41 || $profile == tail41 ]];then
    cd "$here/linux-x64"
    plugins=$(python3 "$S/profile41.py" "$model" "$profile")
    export MODEL20="$model" MODE20=new LD_PRELOAD="$plugins"
elif [[ $profile == p40 || $profile == core40 ]];then
    cd "$here/linux-x64"
    plugins=$(python3 "$S/profile40.py" "$model" "$profile")
    export MODEL20="$model" MODE20=new LD_PRELOAD="$plugins"
elif [[ $profile == p39 ]];then
    cd "$here/linux-x64"
    plugins=$(python3 "$S/profile39.py" "$model" "$profile")
    export MODEL20="$model" MODE20=new LD_PRELOAD="$plugins"
elif [[ $profile == p38 || $profile == mat38 || $profile == att38 ]];then
    cd "$here/linux-x64"
    plugins=$(python3 "$S/profile38.py" "$model" "$profile")
    export MODEL20="$model" MODE20=new LD_PRELOAD="$plugins"
elif [[ $profile == p37 || $profile == lean37 || $profile == pack37 ]];then
    cd "$here/linux-x64"
    plugins=$(python3 "$S/profile37.py" "$model" "$profile")
    export MODEL20="$model" MODE20=new LD_PRELOAD="$plugins"
elif [[ "$profile" == p36 || "$profile" == port || "$profile" == base ]];then
    cd "$here/linux-x64"
    plugins=$(python3 "$S/profile36.py" "$model" "$profile")
    export MODEL20="$model" MODE20=new LD_PRELOAD="$plugins"
elif [[ "$profile" == p34 || "$profile" == p35 ]];then
    cd "$here/linux-x64"
    plugins=$(python3 "$S/profile${profile#p}.py" "$model")
    export MODEL20="$model" MODE20=new LD_PRELOAD="$plugins"
elif [[ "$profile" == portable ]];then
    cd "$here/linux-x64"
    plugins=./portable33.so
    case "$model" in q2|q4|k4|k5|q8|q9) plugins="./common33.so:./bpe23.so:./gdn33.so";;esac
    export LD_PRELOAD="$plugins"
elif [[ "$profile" == p33 ]];then
    cd "$here/linux-x64"
    plugins=./fuse33.so:./gdn33.so:./server33.so:./decode32.so:./attention33.so:./bpe23.so:./extra4.so:./q4phase32.so:./pick20.so:./graphs.so
    export MODEL20=q4 MODE20=new LD_PRELOAD="$plugins"
elif [[ "$profile" != stock ]];then
    cd "$here/linux-x64"
    plugins=./server22.so:./bpe22.so
    if [[ "$profile" == p23 || "$profile" == p23kort ]];then
        plugins=./server23.so:./bpe23.so
        if [[ "$profile" == p23kort ]];then plugins="./prefix23.so:$plugins";fi
    fi
    if [[ "$profile" == p24 ]];then plugins=./prefix23.so:./attention24.so:./server24.so:./bpe23.so;fi
    if [[ "$profile" == p24licht ]];then plugins=./attention24lite.so:./server24.so:./bpe23.so;fi
    if [[ "$profile" == p25 ]];then plugins=./gdn25.so:./server25.so:./attention24lite.so:./bpe23.so;fi
    if [[ "$profile" == p25core ]];then plugins=./gdn25.so:./server24.so:./attention24lite.so:./bpe23.so;fi
    if [[ "$profile" == p26 || "$profile" == p26cache || "$profile" == p26plus ]];then
        plugins=./fuse26.so:./gdn25.so:./server25.so:./attention26.so:./bpe23.so
        if [[ "$profile" == p26cache ]];then plugins="./prefix26.so:$plugins";fi
        if [[ "$profile" == p26plus ]];then plugins="./more26.so:$plugins";fi
    fi
    if [[ "$profile" == p27 ]];then plugins=./fuse26.so:./gdn25.so:./server27.so:./attention27.so:./bpe23.so;fi
    if [[ "$profile" == p27gpu ]];then plugins=./fuse26.so:./gdn25.so:./gpu27.so:./attention27.so:./bpe23.so;fi
    if [[ "$profile" == p28 ]];then plugins=./fuse26.so:./gdn25.so:./server28.so:./attention28.so:./bpe23.so;fi
    if [[ "$profile" == p29 ]];then plugins=./fuse26.so:./gdn25.so:./server29.so:./attention28.so:./bpe23.so;fi
    if [[ "$profile" == p30 ]];then plugins=./fuse30.so:./gdn30.so:./server30.so:./attention30.so:./bpe23.so;fi
    if [[ "$profile" == p32 ]];then plugins=./fuse31.so:./gdn31.so:./server31.so:./decode32.so:./attention31.so:./bpe23.so;fi
    if [[ "$profile" == p31 ]];then plugins=./fuse31.so:./gdn31.so:./server31.so:./attention31.so:./bpe23.so;fi
    plugins+=":./extra4.so:./q4phase22.so:./pick20.so:./graphs.so"
    if [[ "$profile" == p29 || "$profile" == p30 || "$profile" == p31 || "$profile" == p32 ]];then plugins=${plugins/q4phase22.so/q4phase29.so};fi
    if [[ "$profile" == p32 ]];then plugins=${plugins/q4phase29.so/q4phase32.so};fi
    if [[ "$model" == q2 ]];then plugins=./gdn25.so:./server25.so;fi
    export MODEL20="$model" MODE20=new LD_PRELOAD="$plugins"
fi
exec "$B/llama-server" --offline -m "$model_path" --host 127.0.0.1 --port "$port" --alias "$model" --no-ui \
    --cors-origins localhost --no-context-shift -np 1 -c "$ctx" -ngl 99 -b 128 -ub 128 -t 8 -fa on \
    -ctk f16 -ctv f16 --cache-ram 0 --ctx-checkpoints 3 --fit off --temp 0 --seed 61 --no-warmup --reasoning off "${extra[@]}"
