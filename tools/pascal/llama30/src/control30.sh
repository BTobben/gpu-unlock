# Run separately from the benchmark, after build-fallback30.sh, while
# the intermediate stock logits and ordinary phase-29 checkpoints exist.
set -eu
test -s fallback30/q4phase29.so
test -s q4-stock-chat-mix.f32
test -s q4-p29-chat-mix.f32.states
exec 8>"$R/.server.lock"
flock -w 120 8
export O="$O/control"
mkdir -p "$O"/{raw,checks,driver}
cd fallback30
for f in ../*.so ../tokenize22 ../weights ../corpus ../q4-stock-chat-mix.f32 ../q4-p29-chat-mix.f32.states; do
    if [[ ! -e "${f##*/}" ]];then ln -s "$f" .;fi
done
tag=q4-p30-chat-mix
python3 "$S/run.py" "$tag"
python3 "$S/trace.py" "$tag"
python3 "$S/states30.py" mix
cmp "$O/checks/$tag.requests" "$O/../checks/q4-stock-chat-mix.requests"
cmp "$O/checks/$tag.trace.json" "$O/../checks/$tag.trace.json"
cmp "$O/checks/states-mix.json" "$O/../checks/states-mix.json"
grep -E 'P30 fallback|P29 packed=|P20 calls|P30 snapshots' "$O/checks/runtime.txt"
