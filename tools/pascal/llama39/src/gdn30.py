"""Tap the unrounded state immediately after step 32, keeping the same dot products."""
from pathlib import Path
src=(Path(__file__).parent/'gdn25.cu').read_text()
def sub(a,b):
    global src
    assert src.count(a)==1,a
    src=src.replace(a,b)
sub('#include <cstdio>', '#include <cstdio>\n#include "capture30.cuh"')
sub('template<bool Pro>', 'template<bool Pro,bool Save=false>')
sub('float qks,float scale){','float qks,float scale,float *snapshot=nullptr){')
sub('        float result=warp_reduce_sum<8,true>(y);','''        if constexpr(Save){
            if(t==31){
#pragma unroll
                for(int r=0;r<16;r++)snapshot[offset+8*r]=s[r];
            }
        }
        float result=warp_reduce_sum<8,true>(y);''')
sub('        step<true><<<grid,block,0,st>>>(a,params.get(),p->qk_scale,scale);','''        if(float *snapshot=cap.output(n,h,st)){
            step<true,true><<<grid,block,0,st>>>(a,params.get(),p->qk_scale,scale,snapshot);
            CUDA_CHECK(cudaGetLastError());
            cap.send(st);
        }else step<true><<<grid,block,0,st>>>(a,params.get(),p->qk_scale,scale);''')
Path('gdn30.cu').write_text(src)
