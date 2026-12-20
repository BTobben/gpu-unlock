set -eu
g++-14 -O3 -mavx -std=c++17 -Illama/include -Illama/ggml/include "$S/test_top20.cpp" -o test_top20
./test_top20
./test_top20 q4-stock-chat.f32 248320 992
./test_top20 q9-stock-chat.f32 248320 992
