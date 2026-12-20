set -eu
python3 "$S/kv12.py"
g++-14 -O3 -std=c++17 -DNDEBUG -Illama/include -Illama/src -Illama/ggml/include -Illama/ggml/src -Illama/common -Illama/vendor -c kv12.cpp -o kv12.o
