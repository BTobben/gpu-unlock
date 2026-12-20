set -eu
source "$S/flags.sh"
"${nvcc[@]}" -c "$S/tune.cu" -o tune.o
g++-14 tune.o -Wl,--no-as-needed "${libs[@]}" -ldl -o tune
