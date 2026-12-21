set -eu
mkdir -p "$O"/{raw,checks,driver}
for key in "$@";do
  for mode in stock p34;do
    python3 "$S/run.py" "$key-$mode-chat-fine"
  done
  python3 "$S/edge34.py" "$key"
done
