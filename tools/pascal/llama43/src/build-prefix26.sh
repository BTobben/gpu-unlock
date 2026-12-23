set -eu
source "$S/flags.sh"
"${nvcc[@]}" -Xcompiler -fPIC -c "$S/prefix26.cu" -o prefix26.o
g++-14 -shared prefix26.o -Wl,--no-as-needed "${libs[@]}" -ldl -o prefix26.new
mv prefix26.new prefix26.so
