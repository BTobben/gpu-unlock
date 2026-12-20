set -eu
for tag in "$@";do
    python3 "$S/run.py" "$tag"
    if [[ $tag != *-clean ]];then
        python3 "$S/trace.py" "$tag"
    fi
    if [[ $tag == q2-* || $tag == q4-* ]];then
        cmp "$O/checks/${tag%%-*}-stock-chat-wide.requests" "$O/checks/$tag.requests"
    fi
done
