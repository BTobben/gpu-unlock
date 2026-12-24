"""Generate Q6_K bandwidth experiments from the pinned phase 20 arithmetic."""
from pathlib import Path
from kernels29 import sub
src=Path(__file__).resolve().parent
t=(src/'head20.cuh').read_text()
t=t[t.index('template<int N'):]
t=sub(t,'template<int N','template<int Rows,bool One,int N')
t=sub(t,'head20(','head32(')
t=sub(t,'part=threadIdx.y%2,g=threadIdx.y/2','g=One?threadIdx.y:threadIdx.y/2')
t=sub(t,'float sum[N]={};','float sum[2]={};\n    static_assert(N==1);')
t=sub(t,'for(int b=lane/16+2*part;b<Blocks;b+=4){','''for(int pair=0;pair<Blocks;pair+=4){
        #pragma unroll
        for(int p=0;p<(One?2:1);++p){
        int part=One?p:threadIdx.y%2;
        int b=pair+lane/16+2*part;
        if(b>=Blocks)continue;''')
t=t.replace('row/4','row/Rows').replace('row%4','row%Rows').replace('(4*Blocks)','(Rows*Blocks)').replace('sum[t]','sum[part]')
t=t[:t.index('    __shared__ float buf')]+'''    }
    if constexpr(!One){
        __shared__ float buf[G][32];
        if(threadIdx.y%2)buf[g][lane]=sum[1];
        __syncthreads();
        if(threadIdx.y%2)return;
        sum[1]=buf[g][lane];
    }
    float f=warp_reduce_sum<32,true>(sum[0]+sum[1]);
    if(!lane)y[row]=f;
}
'''
t+='''
// Group complete rows into four planes without changing a single weight bit.
template<int Rows>
static __global__ void store32(const unsigned short *src,unsigned short *dst){
    constexpr int count=Rows*10;
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=248320*10*105)return;
    const int base=i/(105*count)*(105*count), b=(i/105)%count,j=i%105;
    int o=j<64?b*64+j:j<96?count*64+b*32+j-64:j<104?count*96+b*8+j-96:count*104+b;
    dst[base+o]=src[i];
}
'''
Path('head32.cuh').write_text(t)
m=(src/'micro29.cu').read_text().replace('#include "kernels29.cuh"','#include "kernels29.cuh"\n#include "head32.cuh"')
m=m[:m.index('        store29<<<')]+'''        store32<32><<<(bytes/2+255)/256,256>>>((unsigned short*)raw,(unsigned short*)alt);
        tests.push_back({"p31",[](){launch_head22<K>(w,x,80,out,Rows,0);}});
#define TRY(R,G,One,Data) tests.push_back({#R "-" #G "-" #One,[](){head32<R,One,1,G,3,true,true,K><<<Rows/G,dim3(32,(One?1:2)*G)>>>((block_q6_K*)Data,x,80,out);}})
        TRY(4,1,true,w);TRY(4,2,true,w);TRY(4,4,true,w);TRY(4,8,true,w);
        TRY(32,1,true,alt);TRY(32,2,true,alt);TRY(32,4,true,alt);TRY(32,8,true,alt);
        TRY(32,1,false,alt);TRY(32,2,false,alt);TRY(32,4,false,alt);
#undef TRY
'''+m[m.index('    }\n    std::vector<float> a('):]
m=m.replace('reps=17,rounds=41','reps=5,rounds=23')
Path('head32.cu').write_text(m)
