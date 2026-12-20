set -eu
for tag in q4-p26-chat-cacheplus q4-p26-chat-cacheplus-sse-clean q4-p26-chat-cacheplus-repeat-sse-clean q4-p26-chat-cacheplus-verify-boundary;do
    python3 "$S/run.py" "$tag"
    if [[ $tag != *-clean ]];then python3 "$S/trace.py" "$tag";fi
    if [[ $tag == *-boundary ]];then
        cmp "$O/checks/$tag.requests" "$O/checks/q4-stock-chat-boundary.requests"
        cmp "$O/raw/$tag.jsonl" "$O/raw/q4-stock-chat-boundary.jsonl"
    else
        cmp "$O/checks/$tag.requests" "$O/reference/phase22.requests"
    fi
done
