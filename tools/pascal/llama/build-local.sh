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
inc=(-Illama/include -Illama/ggml/include)
g++-14 -O2 -std=c++17 -fPIC -shared "${inc[@]}" "$S/audit.cpp" -ldl -o audit.so
g++-14 -O3 -mavx -std=c++17 "${inc[@]}" "$S/test_top.cpp" -o test_top
./test_top
g++-14 -O2 -std=c++17 "$S/test19.cpp" -o test19
./test19
# Extract the exact previous implementation without touching the working tree.
prev="$(mktemp -d "$PWD/reference18.XXXXXXXX")"
trap 'rm -r -- "$prev"' EXIT
git -C "$(git -C "$S" rev-parse --show-toplevel)" archive be2c247fe763da557275acd85508fe13cafdcb66:tools/pascal/llama/src | tar -xf - -C "$prev"
bash "$prev/build.sh"
dest="$S/../linux-x64"
mkdir -p "$dest"
bins=(audit.so server18 server19)
install -m755 "${bins[@]}" "$dest/"
(cd "$dest"; sha256sum "${bins[@]}" >SHA256SUMS)
