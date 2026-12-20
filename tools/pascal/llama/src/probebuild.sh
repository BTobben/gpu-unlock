set -eu
source "$S/flags.sh"
"${nvcc[@]}" -use_fast_math -c "$S/probe15.cu" -o probe15.o
g++-14 probe15.o "${libs[@]}" -ldl -o probe15
