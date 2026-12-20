#!/bin/bash
set -euo pipefail
# Count static signed DP4A sites for the relevant vector-product PTX entries.
for binary in "$B/libggml-cuda.so" experiment small/experiment; do
    echo "${binary##*/}  $(sha256sum "$binary" | cut -d' ' -f1)"
    cuda/bin/cuobjdump -arch sm_61 -ptx "$binary" | awk '
    /[.]entry / {if (f!="" && count) print f,count; f=$0; sub(/^[.]visible /,"",f); count=0}
    /dp4a\.s32\.s32/ {count++}
    END {if (f!="" && count) print f,count}' |
    grep -E '^\.entry _Z(13mul_mat_vec_qIL9ggml_type(6|7|8|12|13|14)E|8pascal_kI)' |
    awk '{print $2,$3}' | sed -E 's/\( / /' | c++filt
done
