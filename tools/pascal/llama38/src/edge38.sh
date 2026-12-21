set -eu
mkdir -p "$O"/{raw,checks,driver}
for key in "$@";do
    for mode in stock p38;do python3 "$S/run.py" "$key-$mode-chat-fine";done
    python3 "$S/edge38.py" "$key" p38
done
