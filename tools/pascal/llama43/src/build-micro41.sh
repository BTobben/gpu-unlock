set -eu
source "$S/flags.sh"
"${nvcc[@]}" -I. -I"$S" -c "$S/micro41.cu" -o micro41.o
g++-14 micro41.o -Wl,--no-as-needed "${libs[@]}" -ldl -o micro41
