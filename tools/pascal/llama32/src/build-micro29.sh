set -eu
source "$S/flags.sh"
python3 "$S/kernels29.py"
"${nvcc[@]}" -I"$S" -I. -c "$S/micro29.cu" -o micro29.o
g++-14 micro29.o -Wl,--no-as-needed "${libs[@]}" -ldl -o micro29.new
mv micro29.new micro29
"${nvcc[@]}" -I"$S" -I. -c -DNATIVE29 "$S/micro29.cu" -o native29.o
g++-14 native29.o -Wl,--no-as-needed "${libs[@]}" -ldl -o native29.new
mv native29.new native29
"${nvcc[@]}" -I"$S" -I. -c -DHEAD29 "$S/micro29.cu" -o head29.o
g++-14 head29.o -Wl,--no-as-needed "${libs[@]}" -ldl -o head29.new
mv head29.new head29
