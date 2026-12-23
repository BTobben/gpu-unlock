set -eu
source "$S/flags.sh"
"${nvcc[@]}" -I. -I"$S" -c "$S/micro43.cu" -o micro43.o
g++-14 micro43.o -Wl,--no-as-needed "${libs[@]}" -ldl -o micro43
