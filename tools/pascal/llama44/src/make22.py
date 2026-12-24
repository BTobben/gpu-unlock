"""Generate phase-22 variants from the original phase-21 sources at build time."""
from pathlib import Path
src=Path(__file__).resolve().parent
def replace(t,old,new):
    assert t.count(old)==1,old
    return t.replace(old,new)
t=(src/'pascal20.cu').read_text()
t=replace(t,'#include "head20.cuh"','#include "head20.cuh"\n#include "launch22.cuh"')
t=replace(t,'    constexpr int G=K>=192?1:2;\n    mat14<K,1,G,2,true><<<rows/(4*G),dim3(32,2*G),0,st>>>((const unsigned char*)w,x,pitch,y,rows);','    launch_mat22<K>((const unsigned char*)w,x,pitch,y,rows,st);')
t=replace(t,'head20<1,2,2,true,true><<<rows/2,dim3(32,4),0,st>>>((const block_q6_K*)packed,a,pitch,out);','launch_head22<10>(packed,a,pitch,out,rows,st);')
Path('q4phase22.cu').write_text(t)
