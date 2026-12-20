set -eu
source "$S/flags.sh"
"${nvcc[@]}" -c "$S/test18.cu" -o test18.o
g++-14 test18.o "${libs[@]}" -ldl -o test18
