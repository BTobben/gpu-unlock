"""Private b13525 templates. Keep the upstream grid for split selection."""
from pathlib import Path
src=Path('llama/ggml/src/ggml-cuda')
def once(s,a,b):
    if s.count(a)!=1:raise ValueError(a)
    return s.replace(a,b)
s=(src/'fattn-common.cuh').read_text()
a="template <int DV, int ncols1, int ncols2, typename T_K_stride, typename T_V_stride>\nvoid launch_fattn("
s=once(s,a,'#include "merge38.cuh"\n'+a)
s=once(s,'&max_blocks_per_sm, fattn_kernel,','&max_blocks_per_sm, grid38 ? grid38 : fattn_kernel,')
s=once(s,'launch_fattn_combine_results<DV>(launch_params,','''last38=parallel_blocks;
        if (merge38 && parallel_blocks <= 32) {
            const int h=DV==128?28:16;
            if(merge38==2 && parallel_blocks==15)
                reduce38<DV,15><<<h,DV,0,main_stream>>>(dst_tmp.ptr,dst_tmp_meta.ptr,(float*)KQV->data,parallel_blocks);
            else reduce38<DV,0><<<h,DV,0,main_stream>>>(dst_tmp.ptr,dst_tmp_meta.ptr,(float*)KQV->data,parallel_blocks);
        } else launch_fattn_combine_results<DV>(launch_params,''')
Path('common38.cuh').write_text(s)
t=(src/'fattn-tile.cuh').read_text().replace('"fattn-common.cuh"','"common38.cuh"')
t=once(t,'bool use_kv_rows, bool use_sparse = false> // D == head size','bool use_kv_rows, bool use_sparse = false, int order38=0> // D == head size')
i=t.index('    const int sequence = blockIdx.z / (ne02/ncols2);')
j=t.index('    const int64_t list =',i)
k=t.index('static void launch_fattn_tile_switch_ncols1',j)
b=t[j:k].replace('blockIdx.y','split38').replace('const int gqa_ratio = ne02 / ne12;', 'const int gqa_ratio = order38 ? (DV==128?7:4) : ne02 / ne12;')
b=b.replace('mask + s33*(sequence % ne33) + s32*(head0 % ne32)', 'mask + (order38 ? 0 : s33*(sequence % ne33) + s32*(head0 % ne32))')
b=once(b,'const int j_dst_unrolled =','''// Group seven heads as (0,1),(2,3),(4,5),(5,6). Only one writer for 5.
        if constexpr(pair38)if(z38%7==3 && c==0)continue;
        const int j_dst_unrolled =''')
t=t[:i]+'''    constexpr bool pair38=DV==128 && order38>=4;
    constexpr unsigned group38=(order38==2 || order38==5 || order38==7) ? (DV==128?7:4) : (order38==3?2:1);
    const unsigned idx38=blockIdx.y+(blockIdx.z%group38)*gridDim.y;
    const unsigned split38=idx38/group38;
    const unsigned z38=blockIdx.z/group38*group38 + idx38%group38;
    const int sequence = order38 ? 0 : z38 / (ne02/ncols2);
    if constexpr(pair38)if(z38%7>=4)return;
    const int head0 = pair38 ? z38/7*7+min(2*(int(z38)%7),5) : z38*ncols2 - sequence*ne02;
'''+b+t[k:]
t=once(t,"nbatch_K  = ggml_cuda_fattn_tile_get_nbatch_K ","nbatch_K  = order38==6 || order38==7 ? 128 : ggml_cuda_fattn_tile_get_nbatch_K ")
Path('tile38.cuh').write_text(t)
