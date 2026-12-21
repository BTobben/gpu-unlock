set -eu
source "$S/flags.sh"
python3 "$S/matrix34.py"
"${nvcc[@]}" -I. -I"$S" -Xcompiler -fPIC -c matrix34.cu -o matrix34.o
g++-14 -shared matrix34.o -Wl,--no-as-needed "${libs[@]}" -ldl -o matrix34.so
