set -eu
mkdir -p "$O"/{raw,checks,driver}
for key in "$@";do
    for mode in stock p39;do python3 "$S/run.py" "$key-$mode-chat-fine";done
    python3 "$S/edge39.py" "$key" p39
done
