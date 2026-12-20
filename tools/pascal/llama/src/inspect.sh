#!/bin/bash
set -euo pipefail
# Static evidence, not a dynamic instruction count.
cuda/bin/cuobjdump -arch sm_61 -ptx "$B/libggml-cuda.so" | awk '
/[.]entry / {if (f!="" && count) print f,count; f=$0; count=0}
/dp4a\.s32\.s32/ {count++}
END {if (f!="" && count) print f,count}' |
grep -E '^\.entry _Z(13mul_mat_vec_q|9mul_mat_q)IL9ggml_type(8|12|13|14|2)E' |
awk '{print $2,$3}' | sed -E 's/\( / /' | c++filt
