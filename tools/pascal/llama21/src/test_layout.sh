set -eu
source "$S/flags.sh"
"${nvcc[@]}" -c "$S/test_layout.cu" -o test_layout.o
g++-14 test_layout.o -Wl,--no-as-needed "${libs[@]}" -ldl -o test_layout
./test_layout
