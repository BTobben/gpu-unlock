set -eu
source "$S/flags.sh"
"${nvcc[@]}" -Xcompiler -fPIC -c "$S/graphs.cu" -o graphs.o
g++-14 -shared graphs.o -Wl,--no-as-needed "${libs[@]}" -ldl -o graphs.so
