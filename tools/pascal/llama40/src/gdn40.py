"""Capture several intermediate FP32 states, keeping the same dot products."""
from pathlib import Path
src=(Path(__file__).parent/'gdn25.cu').read_text()
def sub(a,b):
    global src
    assert src.count(a)==1,a
    src=src.replace(a,b)
sub('#include <cstdio>', '#include <cstdio>\n#include "capture40.cuh"')
sub('template<bool Pro>', 'template<bool Pro,bool Save=false>')
sub('float qks,float scale){','float qks,float scale,float *snapshot=nullptr){')
sub('        float result=warp_reduce_sum<8,true>(y);','''        if constexpr(Save){
            const int pos=t+1+124-a.n;
            if((pos==73 || pos==75 || pos==16 || pos==32 || (pos>=48 && pos<=88 && pos%8==0))){
                const int index=pos<48?pos/16-1:pos==73?6:pos==75?7:(pos-32)/8+2*(pos>=80);
                float *out=snapshot+index*(R31+S31)/sizeof(float);
#pragma unroll
                for(int r=0;r<16;r++)out[offset+8*r]=s[r];
            }
        }
        float result=warp_reduce_sum<8,true>(y);''')
sub('        step<true><<<grid,block,0,st>>>(a,params.get(),p->qk_scale,scale);','''        if(float *snapshot=cap.output(n,h,st)){
            step<true,true><<<grid,block,0,st>>>(a,params.get(),p->qk_scale,scale,snapshot);
            CUDA_CHECK(cudaGetLastError());
            cap.send(st);
        }else step<true><<<grid,block,0,st>>>(a,params.get(),p->qk_scale,scale);''')
Path('gdn40.cu').write_text(src)
