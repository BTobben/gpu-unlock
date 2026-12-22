set -eu
mkdir -p "$O"/{raw,checks,driver}
for key in "$@";do
    for mode in stock p42;do python3 "$S/run.py" "$key-$mode-chat-branches";done
    python3 "$S/compare42.py" "$key" p42
done
