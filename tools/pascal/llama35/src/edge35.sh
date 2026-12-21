set -eu
mkdir -p "$O"/{raw,checks,driver}
for pair in "$@";do
    key=${pair%:*}; p=${pair#*:}
    python3 "$S/run.py" "$key-$p-chat-fine"
    if [[ $p == p35 ]];then python3 "$S/edge35.py" "$key";fi
done
