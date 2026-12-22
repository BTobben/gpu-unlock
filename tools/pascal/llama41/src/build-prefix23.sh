set -eu
source "$S/flags.sh"
"${nvcc[@]}" -Xcompiler -fPIC -c "$S/prefix23.cu" -o prefix23.o
g++-14 -shared prefix23.o -Wl,--no-as-needed "${libs[@]}" -ldl -o prefix23.new
mv prefix23.new prefix23.so
