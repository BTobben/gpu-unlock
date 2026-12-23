set -eu
source "$S/flags.sh"
"${nvcc[@]}" -Xcompiler -fPIC -c "$S/prompt41.cu" -o prompt41.o
g++-14 -shared prompt41.o -Wl,--no-as-needed "${libs[@]}" -ldl -o prompt41.so
