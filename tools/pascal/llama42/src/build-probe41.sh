set -eu
source "$S/flags.sh"
"${nvcc[@]}" -Xcompiler -fPIC -c "$S/probe41.cu" -o probe41.o
g++-14 -shared probe41.o -Wl,--no-as-needed "${libs[@]}" -ldl -o probe41.so
