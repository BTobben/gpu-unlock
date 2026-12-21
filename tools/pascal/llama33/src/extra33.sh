set -eu
mkdir -p "$O"/{driver,raw,checks}
python3 "$S/weights.py" q4
python3 "$S/run.py" q4-stock-chat-wide-clean
for key in p32 p33;do
    python3 "$S/run.py" "q4-$key-chat-wide-clean"
    python3 "$S/compare33.py" q4 "$key"
done
