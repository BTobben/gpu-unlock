set -eu
mkdir -p "$O"/{driver,raw,checks}
for key in "$@";do
    python3 "$S/weights.py" "$key"
    order="stock portable"
    case "$key" in gemma|k4|q8|lfm25|q9|llama1) order="portable stock";;esac
    for mode in $order;do
        tag="$key-$mode-chat-wide-clean"
        python3 "$S/run.py" "$tag"
    done
    python3 "$S/compare33.py" "$key"
done
