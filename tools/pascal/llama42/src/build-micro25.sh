set -eu
source "$S/flags.sh"
test "$(git -C llama rev-parse HEAD)" = a902b6a890a9cbbe706046171c6a4c495ee26b84
python3 - <<'PY'
from pathlib import Path
src=Path('llama/ggml/src/ggml-cuda/gated_delta_net.cu').read_text()
i=src.index('constexpr int gdn_cols_per_warp')
j=src.index('template <typename T, bool KDA, bool keep_rs_t, bool replay = false>',i)
Path('native25.cuh').write_text(src[i:j])
PY
"${nvcc[@]}" -use_fast_math -I. -c "$S/micro25.cu" -o micro25.o
g++-14 micro25.o -Wl,--no-as-needed "${libs[@]}" -ldl -o micro25
