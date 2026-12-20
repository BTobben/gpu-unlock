#!/bin/bash
set -euo pipefail
# Static machine-code counts, not dynamic instruction counts.
cuda/bin/cuobjdump -sass -arch sm_61 experiment | c++filt | awk '
function flush() {if (k!="" && dp) print k,dp,vec,prmt}
/Function : / {flush(); k=$0; sub(/^.*Function : /,"",k); sub(/>\(.*/,">",k);dp=0;vec=0;prmt=0}
/IDP\.4A/ {dp++}
/LDG\..*128/ {vec++}
/PRMT/ {prmt++}
END {flush()}'
