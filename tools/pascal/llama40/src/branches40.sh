set -eu
mkdir -p "$O"/{raw,checks,driver}
for key in "$@";do
    for mode in stock p40;do python3 "$S/run.py" "$key-$mode-chat-branches";done
    python3 "$S/compare40.py" "$key" p40
done
