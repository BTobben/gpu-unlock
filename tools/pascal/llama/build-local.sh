#!/usr/bin/env bash
# Run from an empty build directory. Use a preinstalled b13525 runtime by setting B and C.
set -euo pipefail
export S="$(cd "$(dirname "$0")"/src && pwd)"
export B="${B:-$PWD/llama-b13525}" C="${C:-$PWD/cudart-llama-b13525-bin-ubuntu-cuda-12.8-x64}"
if [[ ! -d llama ]];then
    git clone --depth 1 --branch b13525 https://github.com/ggml-org/llama.cpp.git llama
fi
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
if [[ ! -d "$B" && ! -d "$C" ]];then bash -eu "$S/runtime.sh";fi
export LD_LIBRARY_PATH="$B:$C"
if [[ ! -d cuda ]];then
    python3 "$S/toolkit.py"
    bash "$S/arch-headers.sh"
fi
source "$S/flags.sh"
bash "$S/build.sh"
bash "$S/indexbuild.sh"
inc=(-Illama/include -Illama/ggml/include)
g++-14 -O2 -std=c++17 -fPIC -shared "${inc[@]}" "$S/audit.cpp" -ldl -o audit.so
g++-14 -O3 -mavx -std=c++17 "${inc[@]}" "$S/test_top.cpp" -o test_top
./test_top
g++-14 -O3 -std=c++17 -DQ4_ONLY "${inc[@]}" -Illama/src -Icuda/include -c "$S/switch15.cpp" -o switch15.o
g++-14 -O3 -mavx -std=c++17 "${inc[@]}" -Illama/src -Illama/common -Illama/vendor -c "$S/server15.cpp" -o server15.o
"${nvcc[@]}" -use_fast_math -DSINGLE_PROFILE -c "$S/attention15.cu" -o attention15.o
link_reference() {
    g++-14 -o "$1" server15.o -Wl,-E matrix15.o switch15.o "$2" -ldl "${libs[@]}" -lllama-server-impl -lllama-common -lllama
}
link_reference pascal-server15 attention15.o
link_reference server-combined combined.o
dest="$S/../linux-x64"
mkdir -p "$dest"
bins=(audit.so index10 pascal-server15 server-combined server16)
install -m755 "${bins[@]}" "$dest/"
(cd "$dest"; sha256sum "${bins[@]}" >SHA256SUMS)
