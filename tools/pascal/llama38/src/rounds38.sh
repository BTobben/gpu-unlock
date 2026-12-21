set -eu
bash "$S/series34.sh" q4:p38 q7:mat38 q7:att38 q7:p38 q9:mat38 q9:att38 q9:p38
O="$O/repeat2" bash "$S/series34.sh" q9:p38 q9:att38 q9:mat38 q9:p37 q9:stock q7:p38 q7:att38 q7:mat38 q7:stock q7:p37 q4:p38 q4:p37 q4:lean37 q4:stock
