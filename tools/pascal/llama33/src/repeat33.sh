set -eu
export O="$O/repeat"
bash "$S/recheck33.sh" q4-p33-chat-sse-clean q4-p32-chat-sse-clean q4-stock-chat-sse-clean \
    q4-stock-chat-mix-sse-clean q4-p32-chat-mix-sse-clean q4-p33-chat-mix-sse-clean \
    q4-p33-chat-repeat-sse-clean q4-stock-chat-repeat-sse-clean q4-p32-chat-repeat-sse-clean
export O="$O/extra"
bash "$S/recheck33.sh" q4-p33-chat-wide-clean q4-stock-chat-wide-clean q4-p32-chat-wide-clean
for key in p32 p33;do python3 "$S/compare33.py" q4 "$key";done
