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
for part in build-audit build4 build-graphs build-pick build-server22 build-bpe22 build-tokenize22 build22 build-bpe23 build-server23 build-prefix23 build-server24 build-attention24 build-server25 build-gdn25 build-micro25 build-attention26 build-fuse26 build-prefix26 build-more26 build-micro26 build-server27 build-attention27 build-gpu27 build-server28 build-attention28 build-micro28 build-server29 build-micro29 build29 build-shadow30 build-server30 build-gdn30 build-fuse30 build-attention30 build-gdn31 build-attention31 build-fuse31 build-server31 build-micro32 build-decode32 build-head32 build32 build33-all build-portable33 build-audit33 build34 build-matrix34 build-matrix35 build-micro35 build-micro36 build-matrix36 build-micro37 build-output37 build-micro38 build-attbench38 build-direct38 build-decode38 build-micro39 build-attbench39 build-auxbench39 build-direct39 build-decode39 build-gdn40 build-fuse40 build-attention40 build-server40core build-server40 build-server41 build-probe41 build-micro41 build-direct41 build-mmq41 build-prompt41 build-micro42 build-band42 build-attbench42 build-direct42 build-decode42 build-output43 build-micro43 build-joint43 build-replay43 build-split43;do bash "$S/$part.sh";done
g++-14 -O3 -mavx -std=c++17 -Illama/include -Illama/ggml/include "$S/test_top20.cpp" -o test_top20
./test_top20
mkdir -p linux-x64
bash "$S/build-mmq41.sh" tune
cp split43.so joint43.so output43.so micro43 replay43 direct42.so decode42.so micro42 attbench42 band42 prompt41.so probe41.so micro41 tune41.so mmq41.so direct41.so server41.so server40.so server40core.so attention40.so fuse40.so check40.so gdn40.so direct39.so decode39.so micro39 attbench39 auxbench39 direct38.so decode38.so micro38 attbench38 output37.so pack37.so micro37 matrix36.so port36.so micro36 matrix35.so micro35 server34.so gdn34.so decode34.so matrix34.so words34.so portable33.so common33.so server33.so attention33.so gdn33.so fuse33.so check33.so audit33.so q4phase32.so decode32.so micro32 head32 server31.so gdn31.so fuse31.so check31.so attention31.so shadow30.so server30.so gdn30.so fuse30.so check30.so attention30.so server29.so q4phase29.so micro29 native29 head29 server28.so attention28.so micro28 gpu27.so server27.so attention27.so more26.so fuse26.so check26.so prefix26.so attention26.so micro26 tokenize22 micro25 audit.so bpe22.so server22.so q4phase22.so bpe23.so server23.so extra4.so prefix23.so server24.so attention24.so attention24lite.so gdn25.so server25.so graphs.so pick20.so linux-x64/
(cd linux-x64;sha256sum *.so micro43 replay43 micro42 attbench42 band42 micro41 micro35 micro36 micro37 micro38 attbench38 micro39 attbench39 auxbench39 tokenize22 micro25 micro26 micro28 micro29 native29 head29 micro32 head32 >SHA256SUMS)
