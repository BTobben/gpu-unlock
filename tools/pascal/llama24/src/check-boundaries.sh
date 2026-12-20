set -eu
base=q4-stock-chat-boundary
for tag in "$base" q4-p24-chat-boundary q4-p24-chat-lite-boundary;do
    python3 "$S/run.py" "$tag"
    python3 "$S/trace.py" "$tag"
    cmp "$O/checks/$base.requests" "$O/checks/$tag.requests"
    cmp "$O/raw/$base.jsonl" "$O/raw/$tag.jsonl"
done
unlink "$base.f32"
unlink q4-p24-chat-boundary.f32
unlink q4-p24-chat-lite-boundary.f32
