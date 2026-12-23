set -eu
source "$S/flags.sh"
"${nvcc[@]}" -I"$S" -c "$S/micro35.cu" -o micro35.o
g++-14 micro35.o -Wl,--no-as-needed "${libs[@]}" -ldl -o micro35
