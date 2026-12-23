set -eu
source "$S/flags.sh"
python3 "$S/matrix34.py"
"${nvcc[@]}" -I. -I"$S" -c "$S/micro37.cu" -o micro37.o
g++-14 micro37.o -Wl,--no-as-needed "${libs[@]}" -ldl -o micro37
