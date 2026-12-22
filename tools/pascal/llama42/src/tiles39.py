"""Generate private sm_61 templates. Retain the native split calculation and FP32 ordering."""
from pathlib import Path
from tiles38 import once
m=Path('common38.cuh').read_text()
m=once(m,'#include "merge38.cuh"','#include "merge39.cuh"')
m=once(m,'blocks_num.z = ntiles_z_gqa*K->ne[2]*Q->ne[3];','''blocks_num.z = ntiles_z_gqa*K->ne[2]*Q->ne[3];
        if (width39) blocks_num.z = 4*(8/width39);''')
m=once(m,'ggml_cuda_kernel_launch_params(blocks_num, block_dim, nbytes_shared, main_stream);',
    'ggml_cuda_kernel_launch_params(blocks_num, width39>=4?dim3(32,2*width39,1):block_dim, nbytes_shared, main_stream);')
m=once(m,'if(merge38==2 && parallel_blocks==15)','''if(width39 && parallel_blocks==8)
                reduce38<DV,8><<<h,DV,0,main_stream>>>(dst_tmp.ptr,dst_tmp_meta.ptr,(float*)KQV->data,parallel_blocks);
            else if(merge38==2 && parallel_blocks==15)''')
Path('common39.cuh').write_text(m)
t=Path('tile38.cuh').read_text().replace('common38.cuh','common39.cuh')
i=t.index('    constexpr bool pair38=')
j=t.index('    const int64_t list =',i)
t=t[:i]+'''    // Two tiles of four cover each group of seven. The last tile starts
    // at head three and discards its first output. Never read an eighth head.
    constexpr bool compact39=order38>=8;
    constexpr int groups39=compact39 ? 8/ncols2 : 7;
    constexpr unsigned group38=(order38==5 || (compact39 && (order38&1))) ? groups39 : 1;
    const unsigned idx38=blockIdx.y+(blockIdx.z%group38)*gridDim.y;
    const unsigned split38=idx38/group38;
    const unsigned z38=blockIdx.z/group38*group38 + idx38%group38;
    const int sequence = order38 ? 0 : z38 / (ne02/ncols2);
    const int local39=z38%groups39;
    if constexpr(order38==5)if(local39>=4)return;
    const int head0 = order38 ? z38/groups39*7+(ncols2==8?0:min(local39*ncols2,7-ncols2)) : z38*ncols2-sequence*ne02;
'''+t[j:]
i=t.index('// Group seven heads')
j=t.index('const int j_dst_unrolled',i)
t=t[:i]+'''if constexpr(order38)if(ncols2==8 ? c==7 : (local39==8/ncols2-1 && c==0))continue;
        '''+t[j:]
t=once(t,'__launch_bounds__(ggml_cuda_fattn_tile_get_nthreads(type_K, type_V, DKQ, DV, ncols1*ncols2), ggml_cuda_fattn_tile_get_occupancy(type_K, type_V, DKQ, DV, ncols1*ncols2))',
'''__launch_bounds__((order38>=8 ? 64*ncols2 : ggml_cuda_fattn_tile_get_nthreads(type_K,type_V,DKQ,DV,ncols1*ncols2)), (order38>=8 ? 2 : ggml_cuda_fattn_tile_get_occupancy(type_K,type_V,DKQ,DV,ncols1*ncols2)))''')
t=once(t,'constexpr int nwarps    = ggml_cuda_fattn_tile_get_nthreads ', 'constexpr int nwarps    = order38>=8 ? 2*ncols2 : ggml_cuda_fattn_tile_get_nthreads ')
t=once(t,'nbatch_fa = ggml_cuda_fattn_tile_get_nbatch_fa(type_K, type_V, DKQ, DV, ncols1*ncols2);','nbatch_fa = order38>=8 ? 64 : ggml_cuda_fattn_tile_get_nbatch_fa(type_K, type_V, DKQ, DV, ncols1*ncols2);')
t=once(t,'order38==6 || order38==7 ? 128 :','order38==16 ? 64 : order38>=14 ? 128 : (order38>=12 ? 32 : (order38>=8 ? 64 :')
t=once(t,'ggml_cuda_fattn_tile_get_nbatch_K (type_K, type_V, DKQ, DV, ncols1*ncols2);','ggml_cuda_fattn_tile_get_nbatch_K (type_K, type_V, DKQ, DV, ncols1*ncols2)));')
t=once(t,'Q_f2 + c*s02','Q_f2 + (order38>=16 ? min(c,6) : c)*s02')
Path('tile39.cuh').write_text(t)
