set -eu
mkdir -p "$O"/{raw,checks,driver}
for key in "$@";do
  for mode in stock p36;do python3 "$S/run.py" "$key-$mode-chat-fine";done
  python3 "$S/edge36.py" "$key"
done
