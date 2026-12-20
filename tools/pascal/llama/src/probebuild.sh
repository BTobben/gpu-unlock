set -eu
source "$S/flags.sh"
"${nvcc[@]}" -use_fast_math -c "$S/probe17.cu" -o probe17.o
g++-14 probe17.o "${libs[@]}" -ldl -o probe17
"${nvcc[@]}" -use_fast_math -DPROFILE17 -c "$S/probe17.cu" -o profile17.o
g++-14 profile17.o "${libs[@]}" -ldl -o profile17
