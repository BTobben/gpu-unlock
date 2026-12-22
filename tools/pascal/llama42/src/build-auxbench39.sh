set -eu
source "$S/flags.sh"
"${nvcc[@]}" -I. -I"$S" -c "$S/auxbench39.cu" -o auxbench39.o
g++-14 auxbench39.o -Wl,--no-as-needed "${libs[@]}" -ldl -o auxbench39
