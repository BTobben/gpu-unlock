set -eu
bash "$S/series34.sh" k4:p35 k5:p35
O="$O/repeat2" bash "$S/series34.sh" k5:p35 k5:p34 k5:stock k4:p35 k4:stock k4:p34
O="$O/repeat3" bash "$S/series34.sh" k4:p34 k4:p35 k4:stock k5:stock k5:p35 k5:p34
