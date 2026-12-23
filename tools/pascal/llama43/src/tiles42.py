"""Generate private decode templates. Keep K and the split reductions in b13525 order."""
from pathlib import Path
import tiles32
from tiles32 import once
t=Path('tile32.cuh').read_text()
a=t.index('#ifndef FAST_FP16_AVAILABLE\n    if constexpr((mode32==3')
b=t.index('    // VKQ = V @ KQ',a)
t=t[:a]+'''
#ifndef FAST_FP16_AVAILABLE
    if constexpr(mode32>=9 && !oob_check) {
        static_assert(nbatch_fa==32 && cpw==1 && np==1 && DV==256 && sizeof(T_V)==4 && nwarps==4);
        constexpr bool stage=mode32<=12;
        constexpr int N=(mode32==11 || mode32==12)?16:8;
        static_assert(!stage || nbatch_K*32 >= N*128);
        const float local=KQ[threadIdx.y*32+threadIdx.x];
        const half *v=(const half*)V_h2+2*k_VKQ_0*stride_V2;
        uint2 *cache=(uint2*)KV_tmp;
        #pragma unroll 1
        for(int base=0;base<32;base+=N){
            if constexpr(stage){
                __syncthreads();
                #pragma unroll
                for(int r=threadIdx.y;r<N;r+=4)
                    ((uint4*)cache)[32*r+threadIdx.x]=__ldg((const uint4*)(v+2*(base+r)*stride_V2+8*threadIdx.x));
                __syncthreads();
            }
            #pragma unroll
            for(int r=0;r<N;r++){
                float p=__shfl_sync(0xffffffff,local,base+r);
                #pragma unroll
                for(int i=0;i<2;i++){
                    const uint2 pack=stage?cache[r*64+i*32+threadIdx.x]:
                        __ldg((const uint2*)(v+2*(base+r)*stride_V2+128*i+4*threadIdx.x));
                    const float2 a=__half22float2(*reinterpret_cast<const half2*>(&pack.x));
                    const float2 b=__half22float2(*reinterpret_cast<const half2*>(&pack.y));
                    VKQ[2*i].x+=a.x*p; VKQ[2*i].y+=a.y*p;
                    VKQ[2*i+1].x+=b.x*p; VKQ[2*i+1].y+=b.y*p;
                }
            }
        }
        __syncthreads();
        return;
    }
#endif
'''+t[b:]
t=once(t,'order28==8','order28==8 || (order28>=9 && order28%2==0)')
t=once(t,'__shared__ float KV_tmp[','__shared__ __align__(16) float KV_tmp[')
Path("tile42.cuh").write_text(t)
# 15+ keep b13525 V staging and only change block assignment and final reduction.
t=once(t,'if constexpr(mode32>=9 && !oob_check)','if constexpr(mode32>=9 && mode32<15 && !oob_check)')
t=once(t,'const unsigned split28=idx28/group28;', '''const unsigned raw42=idx28/group28;
    const unsigned split28=(order28==17 || order28==18)?gridDim.y-1-raw42:
        (order28==19 || order28==20)?(raw42+blockIdx.z/group28*4)%gridDim.y:raw42;''')
t=once(t,'group28=(order28==2 ||','group28=order28==21 ? 2 : (order28==2 ||')
t=once(t,'#include "common32.cuh"','#include "common42.cuh"')
Path('tile42.cuh').write_text(t)
m=Path('common32.cuh').read_text()
m=once(m,'#include "merge32.cuh"','#include "merge42.cuh"')
m=once(m,'if (merge32 && parallel_blocks <= 32)', '''if (special42 && parallel_blocks==15) {
            reduce42<<<16,256,0,main_stream>>>(dst_tmp.ptr,dst_tmp_meta.ptr,(float*)KQV->data);
        } else if (merge32 && parallel_blocks <= 32)''')
Path('common42.cuh').write_text(m)
