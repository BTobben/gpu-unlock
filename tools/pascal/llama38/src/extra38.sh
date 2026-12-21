set -eu
mkdir -p "$O"/{raw,checks,driver}
for mode in stock mat38;do python3 "$S/run.py" "q9-$mode-chat-fine";done
python3 "$S/edge38.py" q9 mat38
