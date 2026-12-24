set -eu
source "$S/flags.sh"
"${nvcc[@]}" -I"$S" -c "$S/micro36.cu" -o micro36.o
g++-14 micro36.o -Wl,--no-as-needed "${libs[@]}" -ldl -o micro36
