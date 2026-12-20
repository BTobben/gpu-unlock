set -eu
base=q4-stock-chat-boundary
for tag in "$base" q4-p26-chat-verify-boundary q4-p26-chat-cache-verify-boundary;do
    python3 "$S/run.py" "$tag"
    python3 "$S/trace.py" "$tag"
    cmp "$O/checks/$base.requests" "$O/checks/$tag.requests"
    cmp "$O/raw/$base.jsonl" "$O/raw/$tag.jsonl"
done
