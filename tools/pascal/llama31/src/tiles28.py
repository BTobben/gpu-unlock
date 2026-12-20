"""Generate bounded CUDA tile specializations for the pinned 16:4 GQA shape."""
from pathlib import Path
src=Path('llama/ggml/src/ggml-cuda')
common=(src/'fattn-common.cuh').read_text()
a='const int ntiles_dst   = ntiles_x *'
assert common.count(a)==1
# Preserve the original 124-query grid in the split selection heuristic.
# For single-token decode and the last four queries retain their native grid.
Path('common28.cuh').write_text(common.replace(a,'const int ntiles_dst   = (ncols1*ncols2==32 ? 4*ncols2 : ntiles_x) *'))
t=(src/'fattn-tile.cuh').read_text().replace('"fattn-common.cuh"','"common28.cuh"')
a='bool use_kv_rows, bool use_sparse = false> // D == head size'
assert t.count(a)==1
t=t.replace(a,'bool use_kv_rows, bool use_sparse = false, int order28=0> // D == head size')
i=t.index('    const int sequence = blockIdx.z / (ne02/ncols2);')
j=t.index('    const int64_t list =',i)
k=t.index('static void launch_fattn_tile_switch_ncols1',j)
# Transpose the four related heads and the split indices. Consecutive
# blocks then visit the same K/V slice. Keep logical indices for stores.
b=t[j:k].replace('blockIdx.y','split28').replace('const int gqa_ratio = ne02 / ne12;', 'const int gqa_ratio = order28 ? 4 : ne02 / ne12;')
b=b.replace('mask + s33*(sequence % ne33) + s32*(head0 % ne32)', 'mask + (order28 ? 0 : s33*(sequence % ne33) + s32*(head0 % ne32))')
t=t[:i]+'''    constexpr unsigned group28=order28==2 ? 4/ncols2 : 1;
    const unsigned idx28=blockIdx.y+(blockIdx.z%group28)*gridDim.y;
    const unsigned split28=idx28/group28;
    const unsigned z28=blockIdx.z/group28*group28 + idx28%group28;
    const int sequence = order28 ? 0 : z28 / (ne02/ncols2);
    const int head0 = z28*ncols2 - sequence*ne02;
'''+b+t[k:]
Path('tile28.cuh').write_text(t)
