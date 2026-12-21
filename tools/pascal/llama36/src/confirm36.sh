set -eu
# Keep each model together. Reverse the contiguous second block.
O="$O/repeat3" bash "$S/series34.sh" lfm25:stock lfm25:p34 lfm25:port lfm25:p36 lfm3:p34 lfm3:stock lfm3:p36 lfm3:port q08:stock q08:base q08:port q08:p36 q25:stock q25:base q25:p36 q25:port k4:stock k4:p35 k4:p36 k5:p35 k5:stock k5:p36
