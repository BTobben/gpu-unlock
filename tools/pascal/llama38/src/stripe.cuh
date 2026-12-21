#pragma once
// Four consecutive rows, two coalesced int4 planes, one scale plane.
// Each block owns the entire stripe while transposing in either direction.
template<int K,bool Reverse> __global__ void stripe14(uint4 *data){
    constexpr int words=4*K*18/16;
    __shared__ uint4 buf[words];
    auto p=data+blockIdx.x*words;
    for(int i=threadIdx.x;i<words;i+=256)buf[i]=p[i];
    __syncthreads();
    auto src=(const unsigned short*)buf;
    auto dst=(unsigned short*)p;
    for(int i=threadIdx.x;i<36*K;i+=256){
        int r=i/(9*K),b=i/9%K,j=i%9-1;
        int at=j<0?32*K+4*b+r:(r/2)*16*K+16*b+8*(j/4)+4*(r%2)+j%4;
        dst[Reverse?i:at]=src[Reverse?at:i];
    }
}
template<int K,int N,int Groups,int U,bool Stream>
__global__ void mat14(const unsigned char *__restrict__ weights,const block_q8_1 *__restrict__ x,
                      int pitch,float *__restrict__ out,int rows){
    const int lane=threadIdx.x,g=threadIdx.y>>1,part=threadIdx.y&1;
    const int row=4*(blockIdx.x*Groups+g);
    const auto *w=weights+row*K*18;
    float sum[N][4]={};
    #pragma unroll U
    for(int j=0;j<K;j+=32){
        int b=j+part*16+lane/2;
        if(b>=K)continue;
        auto p=(const int4*)w+2*b+(lane&1);
        int4 a=Stream?__ldcg(p):__ldg(p);
        int4 c=Stream?__ldcg(p+2*K):__ldg(p+2*K);
        auto h=__ldg((const uint2*)(w+64*K)+b);
        float2 s=__half22float2(*reinterpret_cast<half2*>(&h.x));
        float2 u=__half22float2(*reinterpret_cast<half2*>(&h.y));
        int v[4][2]={{a.x,a.y},{a.z,a.w},{c.x,c.y},{c.z,c.w}};
        float d[4]={s.x,s.y,u.x,u.y};
        #pragma unroll
        for(int t=0;t<N;t++){
            auto &q=x[pitch*t+b];int l=2*(lane&1);
            int z[]={get_int_b4(q.qs,l),get_int_b4(q.qs,l+4),get_int_b4(q.qs,l+1),get_int_b4(q.qs,l+5)};
            #pragma unroll
            for(int r=0;r<4;r++)sum[t][r]+=vec_dot_q4_0_q8_1_impl<2>(v[r],z,d[r],q.ds);
        }
    }
    __shared__ float buf[Groups][N][4][32];
    if(part)for(int t=0;t<N;t++)for(int r=0;r<4;r++)buf[g][t][r][lane]=sum[t][r];
    __syncthreads();
    if(part)return;
    #pragma unroll
    for(int t=0;t<N;t++){
        #pragma unroll
        for(int r=0;r<4;r++){
            float y=warp_reduce_sum<32,true>(sum[t][r]+buf[g][t][r][lane]);
            if(!lane)out[t*rows+row+r]=y;
        }
    }
}
