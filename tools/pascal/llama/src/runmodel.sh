#!/bin/bash
set -euo pipefail
k="$1"
python3 "$S/weights.py" "$k"
case "$k" in
    7B-Q4|7B-Q5) python3 "$S/runs.py" "$k" main control context long cache
                 python3 "$S/text.py" "$k" ;;
    *) python3 "$S/runs.py" "$k" main ;;
esac
python3 "$S/results.py" "$O"
