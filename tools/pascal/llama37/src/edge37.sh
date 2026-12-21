set -eu
mkdir -p "$O"/{raw,checks,driver}
for key in "$@";do
  python3 "$S/run.py" "$key-stock-chat-fine"
  modes=(p37)
  if [[ $key == q4 ]];then modes=(lean37 p37);fi
  if [[ $key == q7 ]];then modes=(pack37 p37);fi
  for mode in "${modes[@]}";do
    python3 "$S/run.py" "$key-$mode-chat-fine"
    python3 "$S/edge37.py" "$key" "$mode"
  done
done
