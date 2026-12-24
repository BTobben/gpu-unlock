"""Reuse the phase-22 DP4A primitive and preserve the original order of additions."""
from pathlib import Path
src=Path(__file__).resolve().parent
def sub(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
q=(src/'stripe.cuh').read_text()
s=q[q.index('template<int K,bool'):q.index('template<int K,int N')]
s=sub(s,'stripe14(uint4 *data)','stripe29(const uint4 *input,uint4 *data)')
s=sub(s,'buf[i]=p[i]','buf[i]=input[blockIdx.x*words+i]')
h=(src/'head20.cuh').read_text()
p=h[h.index('template<bool Back'):h.index('static void plane_layout')]
p=sub(p,'plane20(uint4 *data)','plane29(const uint4 *input,uint4 *data)')
p=sub(p,'buf[i]=data[i]','buf[i]=input[blockIdx.x*W+i]')
# Store all Q6_K rows plane by plane so that each group starts aligned.
p+="""
__global__ void store29(const unsigned short *src,unsigned short *dst){
    constexpr int count=248320*10;
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=count*105)return;
    const int b=i/105,j=i%105;
    int o=j<64?b*64+j:j<96?count*64+b*32+j-64:j<104?count*96+b*8+j-96:count*104+b;
    dst[o]=src[i];
}
"""
h=h[h.index('template<int N'):].replace('head20(','head29(')
h=sub(h,'wt+(row/4)*(4*Blocks)*210','wt')
h=sub(h,'(row%4)*Blocks','row*Blocks').replace('(4*Blocks)','(248320*Blocks)')
q=q[q.index('template<int K,int N'):]
# Decode with one warp per group of four rows. Separate even/odd chunks
# so the order of the previous two-warp reduction is unchanged.
a=sub(q,'mat14(','single29(')
a=sub(a,'g=threadIdx.y>>1,part=threadIdx.y&1','g=threadIdx.y')
a=sub(a,'float sum[N][4]={};','static_assert(N==1);float sum[2][4]={};')
a=sub(a,'int b=j+part*16+lane/2;', '''#pragma unroll
        for(int part=0;part<2;part++){
        int b=j+part*16+lane/2;''')
a=a[:a.index('    __shared__ float buf')].replace('sum[t][r]','sum[part][r]')+'''
    }
    #pragma unroll
    for(int r=0;r<4;r++){
        float y=warp_reduce_sum<32,true>(sum[0][r]+sum[1][r]);
        if(!lane)out[row+r]=y;
    }
}
'''
# For a four-token batch Pascal llama.cpp uses four partitions per dot.
m=sub(q,'mat14(','four29(')
m=sub(m,'g=threadIdx.y>>1,part=threadIdx.y&1','g=threadIdx.y>>2,part=threadIdx.y&3')
m=sub(m,'j+=32','j+=64')
m=sub(m,'buf[Groups][N]','buf[Groups][3][N]')
m=sub(m,'buf[g][t][r][lane]=','buf[g][part-1][t][r][lane]=')
m=sub(m,'float y=warp_reduce_sum<32,true>(sum[t][r]+buf[g][t][r][lane]);','''float v=sum[t][r];
            #pragma unroll
            for(int i=0;i<3;i++)v+=buf[g][i][t][r][lane];
            float y=warp_reduce_sum<32,true>(v);''')
Path('kernels29.cuh').write_text('#pragma once\n'+s+p+h+a+m)
