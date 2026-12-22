"""Private copies of b13525 templates. Preserve the reference grid even if register usage changes."""
from pathlib import Path
import tiles28
def once(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
s=Path("common28.cuh").read_text()
a="template <int DV, int ncols1, int ncols2, typename T_K_stride, typename T_V_stride>\nvoid launch_fattn("
s=once(s,a,'#include "merge32.cuh"\n'+a)
s=once(s,'&max_blocks_per_sm, fattn_kernel,','&max_blocks_per_sm, grid32 ? grid32 : fattn_kernel,')
s=once(s,'launch_fattn_combine_results<DV>(launch_params,','''last32=parallel_blocks;
        if (merge32 && parallel_blocks <= 32) {
            reduce32<<<16,256,0,main_stream>>>(dst_tmp.ptr,dst_tmp_meta.ptr,(float*)KQV->data,parallel_blocks);
        } else launch_fattn_combine_results<DV>(launch_params,''')
Path('common32.cuh').write_text(s)
t=Path("tile28.cuh").read_text().replace('common28.cuh','common32.cuh')
i=t.index('// Function that performs a single iteration of the main loop')
j=t.index('    // VKQ = V @ KQ',i)
t=t[:i]+t[i:j].replace('template <int warp_size,','template <int mode32, int warp_size,',1)+'''
#ifndef FAST_FP16_AVAILABLE
    if constexpr((mode32==3 || mode32==7 || mode32==8) && !oob_check) {
        static_assert(nbatch_fa==32 && cpw==1 && np==1 && DV==256 && sizeof(T_V)==4);
        const float local=KQ[threadIdx.y*32+threadIdx.x];
        const half *v=(const half*)V_h2+2*k_VKQ_0*stride_V2;
        #pragma unroll
        for(int r=0;r<32;r++){
            const float p=__shfl_sync(0xffffffff,local,r);
            #pragma unroll
            for(int i=0;i<2;i++){
                const uint2 pack=__ldg((const uint2*)(v+2*r*stride_V2+128*i+4*threadIdx.x));
                const float2 a=__half22float2(*reinterpret_cast<const half2*>(&pack.x));
                const float2 b=__half22float2(*reinterpret_cast<const half2*>(&pack.y));
                if constexpr(mode32==3) {
                    VKQ[2*i].x+=a.x*p; VKQ[2*i].y+=a.y*p;
                    VKQ[2*i+1].x+=b.x*p; VKQ[2*i+1].y+=b.y*p;
                } else {
                    VKQ[2*i].x=__fmaf_rn(a.x,p,VKQ[2*i].x);
                    VKQ[2*i].y=__fmaf_rn(a.y,p,VKQ[2*i].y);
                    VKQ[2*i+1].x=__fmaf_rn(b.x,p,VKQ[2*i+1].x);
                    VKQ[2*i+1].y=__fmaf_rn(b.y,p,VKQ[2*i+1].y);
                }
            }
        }
        __syncthreads();
        return;
    }
#endif
'''+t[j:]
# Controlled experiments with alternate K staging and head traversal.
t=once(t,"order28==2 ? 4/ncols2 : 1","(order28==2 || order28==6 || order28==8) ? 4 : 1")
t=once(t,"nbatch_K  = ggml_cuda_fattn_tile_get_nbatch_K ","nbatch_K  = order28==4 ? 32 : (order28==5 || order28==6) ? 128 : ggml_cuda_fattn_tile_get_nbatch_K ")
assert t.count('flash_attn_tile_iter<warp_size,')==3
Path('tile32.cuh').write_text(t.replace('flash_attn_tile_iter<warp_size,','flash_attn_tile_iter<order28,warp_size,'))
