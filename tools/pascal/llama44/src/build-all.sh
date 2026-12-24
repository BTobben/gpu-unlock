#!/usr/bin/env bash
set -euo pipefail
export S="$(cd "$(dirname "$0")" && pwd)"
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
for part in build-audit build4 build-graphs build-pick build-server22 build-bpe22 build-tokenize22 build22 build-bpe23 build-server23 build-prefix23 build-server24 build-attention24 build-server25 build-gdn25 build-micro25 build-attention26 build-fuse26 build-prefix26 build-more26 build-micro26 build-server27 build-attention27 build-gpu27 build-server28 build-attention28 build-micro28 build-server29 build-micro29 build29 build-shadow30 build-server30 build-gdn30 build-fuse30 build-attention30 build-gdn31 build-attention31 build-fuse31 build-server31 build-micro32 build-decode32 build-head32 build32 build33-all build-portable33 build-audit33 build34 build-matrix34 build-matrix35 build-micro35 build-micro36 build-matrix36 build-micro37 build-output37 build-micro38 build-attbench38 build-direct38 build-decode38 build-micro39 build-attbench39 build-auxbench39 build-direct39 build-decode39 build-gdn40 build-fuse40 build-attention40 build-server40core build-server40 build-server41 build-probe41 build-micro41 build-direct41 build-mmq41 build-prompt41 build-micro42 build-band42 build-attbench42 build-direct42 build-decode42 build-output43 build-micro43 build-joint43 build-replay43 build-split43 build-rope44 build-output44 build-trace44 build-locate44 build-replay44;do bash "$S/$part.sh";done
g++-14 -O3 -mavx -std=c++17 -Illama/include -Illama/ggml/include "$S/test_top20.cpp" -o test_top20
./test_top20
mkdir -p linux-x64
bash "$S/build-mmq41.sh" tune
files=(attention40.so audit33.so bpe23.so decode32.so direct39.so direct41.so fuse40.so gdn40.so graphs.so joint43.so locate44 mmq41.so output37.so output43.so output44.so pick20.so prompt41.so replay44 rope44.so server41.so tokenize22 trace44.so)
cp "${files[@]}" linux-x64/
(cd linux-x64;sha256sum "${files[@]}" >SHA256SUMS)
