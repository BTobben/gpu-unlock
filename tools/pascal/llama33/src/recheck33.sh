set -eu
mkdir -p "$O"/{driver,raw,checks}
python3 "$S/weights.py" q4
for tag in "$@";do
    export P33_CLOCK="$O/driver/$tag.windows"
    test ! -f "$P33_CLOCK"
    python3 "$S/monitor33.py" "$O/driver/$tag.process.csv" &
    watcher=$!
    finishwatch() {
        kill -TERM "$watcher" || :
        wait "$watcher"
    }
    trap finishwatch EXIT
    python3 "$S/run.py" "$tag"
    trap - EXIT
    finishwatch
    test -s "$P33_CLOCK"
    grep -q ',server,' "$O/driver/$tag.process.csv"
done
