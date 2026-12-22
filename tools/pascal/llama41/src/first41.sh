set -eu
mkdir -p "$O"/{driver,raw,checks}
python3 "$S/run.py" q4-p41-chat-wide-firstscore-clean
python3 "$S/first41.py"
