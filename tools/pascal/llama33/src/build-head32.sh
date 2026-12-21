set -eu
source "$S/flags.sh"
python3 "$S/head32.py"
"${nvcc[@]}" -I"$S" -I. -c -DHEAD29 -DNATIVE29 head32.cu -o head32.o
g++-14 head32.o -Wl,--no-as-needed "${libs[@]}" -ldl -o head32.new
mv head32.new head32
