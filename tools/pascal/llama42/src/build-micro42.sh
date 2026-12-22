set -eu
source "$S/flags.sh"
"${nvcc[@]}" -I. -I"$S" -c "$S/micro42.cu" -o micro42.o
g++-14 micro42.o -Wl,--no-as-needed "${libs[@]}" -ldl -o micro42
