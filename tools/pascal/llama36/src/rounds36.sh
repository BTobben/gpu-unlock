set -eu
bash "$S/series34.sh" lfm25:port lfm25:p36 lfm3:p36 lfm3:port q08:port q08:p36 q25:p36 q25:port k4:p36 k5:p36
O="$O/repeat2" bash "$S/series34.sh" k5:p36 k5:stock k5:p35 k4:p36 k4:p35 k4:stock q25:port q25:p36 q25:base q25:stock q08:p36 q08:port q08:base q08:stock lfm3:port lfm3:p36 lfm3:stock lfm3:p34 lfm25:p36 lfm25:port lfm25:p34 lfm25:stock
