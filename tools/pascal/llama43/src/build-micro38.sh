set -eu
source "$S/flags.sh"
"${nvcc[@]}" -I. -I"$S" -c "$S/micro38.cu" -o micro38.o
g++-14 micro38.o -Wl,--no-as-needed "${libs[@]}" -ldl -o micro38
