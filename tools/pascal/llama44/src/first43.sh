set -eu
mkdir -p "$O"/{driver,raw,checks}
python3 "$S/run.py" q4-p43-chat-wide-firstscore-clean
python3 "$S/first43.py"
