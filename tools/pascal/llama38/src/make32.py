"""Install the selected Q6_K packing and warp layout in the phase-29 module."""
from pathlib import Path
import make22,make29,head32
from kernels29 import sub
path=Path(__file__).resolve().parent
src=Path('q4phase29.cu').read_text()
src=sub(src,'#include "launch29.cuh"','#include "head32.cuh"\n#include "launch32-head.cuh"')
t=(path/'launch29.cuh').read_text()
t=sub(t,'plane29<false><<<rows/4,240,0,st>>>((const uint4*)src,(uint4*)dst);','''store32<32><<<(rows*10*105+255)/256,256,0,st>>>((const unsigned short*)src,(unsigned short*)dst);''')
t=sub(t,'launch_head22<10>(w,x,pitch,out,rows,st);','''constexpr int g=2;
    constexpr bool one=true;
    head32<32,one,1,g,3,true,true,10><<<rows/g,dim3(32,(one?1:2)*g),0,st>>>((const block_q6_K*)w,x,pitch,out);''')
Path('launch32-head.cuh').write_text(t)
Path('q4phase32.cu').write_text(src)
