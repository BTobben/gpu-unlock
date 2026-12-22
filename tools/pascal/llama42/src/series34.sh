set -eu
mkdir -p "$O"/{driver,raw,checks}
for pair in "$@";do
  key=${pair%:*}; mode=${pair#*:}; tag="$key-$mode-chat-wide-clean"
  if [[ ! -e "$key.verified" ]];then python3 "$S/weights.py" "$key";touch "$key.verified";fi
  bash "$S/watch34.sh" "$tag"
  python3 "$S/record34.py" "$tag"
done
