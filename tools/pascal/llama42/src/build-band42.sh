set -eu
source "$S/flags.sh"
"${nvcc[@]}" -I. -I"$S" -c "$S/band42.cu" -o band42.o
g++-14 band42.o -Wl,--no-as-needed "${libs[@]}" -ldl -o band42
