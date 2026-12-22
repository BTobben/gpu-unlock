set -eu
bash "$S/series34.sh" q4:p39 q7:p39
O="$O/repeat2" bash "$S/series34.sh" q7:p39 q4:p39 q7:stock q7:p37 q7:p38 q4:p38 q4:p37 q4:lean37 q4:stock
