set -eu
source "$S/flags.sh"
"${nvcc[@]}" -c "$S/bandwidth.cu" -o bandwidth.o
g++-14 bandwidth.o -L"$C" -l:libcudart.so.12 -o bandwidth
./bandwidth
