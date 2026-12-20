set -eu
base=q4-stock-chat-boundary
for tag in "$base" q4-p27-chat-boundary q4-p27-chat-device-boundary;do
    python3 "$S/run.py" "$tag"
    python3 "$S/trace.py" "$tag"
    cmp "$O/checks/$base.requests" "$O/checks/$tag.requests"
done
