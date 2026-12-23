set -eu
source "$S/flags.sh"
"${nvcc[@]}" -I. -I"$S" -c "$S/micro39.cu" -o micro39.o
g++-14 micro39.o -Wl,--no-as-needed "${libs[@]}" -ldl -o micro39
