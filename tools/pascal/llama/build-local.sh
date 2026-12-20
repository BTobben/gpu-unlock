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
bash "$S/microbuild.sh"
inc=(-Illama/include -Illama/ggml/include)
g++-14 -O2 -std=c++17 -fPIC -shared "${inc[@]}" "$S/audit.cpp" -ldl -o audit.so
g++-14 -O3 -mavx -std=c++17 "${inc[@]}" "$S/test_top.cpp" -o test_top
./test_top
# Extract the exact previous implementation without touching the working tree.
prev="$(mktemp -d "$PWD/reference17.XXXXXXXX")"
trap 'rm -r -- "$prev"' EXIT
git -C "$(git -C "$S" rev-parse --show-toplevel)" archive b0c3e9caef58d5b1a6e7f3eda565686d842fef09:tools/pascal/llama/src | tar -xf - -C "$prev"
bash "$prev/build.sh"
dest="$S/../linux-x64"
mkdir -p "$dest"
bins=(audit.so server17 server18 test18)
install -m755 "${bins[@]}" "$dest/"
(cd "$dest"; sha256sum "${bins[@]}" >SHA256SUMS)
