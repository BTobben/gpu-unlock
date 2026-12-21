set -eu
source "$S/flags.sh"
sed -n '/^__global__ void silu_pack/,/^#ifdef VERIFY26/{ /^#ifdef VERIFY26/!p; }' "$S/fuse26.cu" >ff26.cuh
sed -n '/^struct View26 /,/^bool shape(/{ /^bool shape(/!p; }' "$S/attention26.cu" >snapshot26.cuh
"${nvcc[@]}" -use_fast_math -I. -c "$S/micro26.cu" -o micro26.o
g++-14 micro26.o -Wl,--no-as-needed "${libs[@]}" -ldl -o micro26
