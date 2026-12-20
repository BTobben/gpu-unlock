// Single-vector kernels for the reversible 32-block layout.
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "vecdotq.cuh"
#include <type_traits>
#include "tiles.cuh"

// The aligned 16-byte header contains two halves and all twelve scale bytes.
// PRMT gathers two scales and two minima without per-thread local arrays.
template<int Q> __device__ __forceinline__ float dot4(const void * __restrict__ w,
        const block_q8_1 * __restrict__ x, int b, int lane) {
    constexpr int size=Q==12?144:176;
    auto p=(const unsigned char*)w+(b/32)*(size*32);
    const uint4 h=__ldg((const uint4*)(p+(size-16)*32)+(b%32));
    const int j=lane/4,i=lane%4;
    const unsigned sel=(j&1)?0x7632:0x5410;
    unsigned s=__byte_perm(h.y,h.z,sel);
    unsigned a=__byte_perm(h.w,h.w>>4,sel);
    unsigned sm=j<2 ? (s&0x3f3f3f3fu) : ((a&0x0f0f0f0fu)|((s>>2)&0x30303030u));
    uint2 v=__ldg((const uint2*)p+16*(b%32)+lane);
    unsigned vl=v.x,vr=v.y,hl=0,hr=0;
    if constexpr(Q==13) {
        const auto *high=(const unsigned *)(p+4096)+8*(b%32)+i;
        hl=high[0]>>(2*j);hr=high[4]>>(2*j);
    }
    float d=0,m=0;
    #pragma unroll
    for(int r=0;r<2;r++) {
        const block_q8_1 &t=x[2*j+r];
        const int *u=(const int*)t.qs+i;
        unsigned l=(vl>>(4*r))&0x0f0f0f0f, z=(vr>>(4*r))&0x0f0f0f0f;
        if constexpr(Q==13){
            l|=(hl<<(4-r))&0x10101010;z|=(hr<<(4-r))&0x10101010;
        }
        int prod=ggml_cuda_dp4a(l,u[0],ggml_cuda_dp4a(z,u[4],0));
        int sum=ggml_cuda_dp4a(0x01010101,u[0],ggml_cuda_dp4a(0x01010101,u[4],0));
        float dx=__low2float(t.ds);
        d+=dx*(prod*(int)((sm>>(8*r))&63));
        m+=dx*(sum*(int)((sm>>(16+8*r))&63));
    }
    return __half2float(__ushort_as_half(h.x&65535))*d-__half2float(__ushort_as_half(h.x>>16))*m;
}

template<int Q, bool fast> __device__ __forceinline__ float dot(const void *w,
        const block_q8_1 *x,int b,int lane) {
    if constexpr (Q==14 && fast) return dot6<Q>(w,x,b,lane);
    else if constexpr(Q==14) return vec_dot_q6_K_q8_1(w,x,b,lane*2);
    else if constexpr (fast) return dot4<Q>(w,x,b,lane);
    else if constexpr (Q==12) return vec_dot_q4_K_q8_1(w,x,b,lane*2);
    else return vec_dot_q5_K_q8_1(w,x,b,lane*2);
}

// Each row keeps the two original partial sums and the same warp reduction.
// R=2 reuses activations for a pair of rows, W selects the number of warps per row.
template<int Q,int NB,int W,int R,bool fast,int CTA,int UNROLL>
__global__ void gp104(const void *__restrict__ w,const block_q8_1 *__restrict__ x,
                      float *__restrict__ y,const float *__restrict__ bias) {
    constexpr int groups=CTA/W;
    unsigned lane=threadIdx.x,group=threadIdx.y/W,local=lane%16,band=lane/16;
    unsigned row=(blockIdx.x*groups+group)*R;
    float a[R]={},b[R]={};
    if constexpr(W==1) {
        #pragma unroll UNROLL
        for(int j=0;j<NB;j+=4){
            unsigned k=j+band;
            #pragma unroll
            for(int r=0;r<R;r++){
                unsigned base=(row+r)*NB+k;
                a[r]+=dot<Q,fast>(w,x+8*k,base,local);
                if(k+2<NB)b[r]+=dot<Q,fast>(w,x+8*(k+2),base+2,local);
            }
        }
        #pragma unroll
        for(int r=0;r<R;r++)a[r]+=b[r];
    } else {
        __shared__ float part[groups][R][32];
        unsigned half=threadIdx.y%2;
        #pragma unroll UNROLL
        for(unsigned k=band+2*half;k<NB;k+=4){
            #pragma unroll
            for(int r=0;r<R;r++)a[r]+=dot<Q,fast>(w,x+8*k,(row+r)*NB+k,local);
        }
        if(half)for(int r=0;r<R;r++)part[group][r][lane]=a[r];
        __syncthreads();
        if(half)return;
        #pragma unroll
        for(int r=0;r<R;r++)a[r]+=part[group][r][lane];
    }
    #pragma unroll
    for(int r=0;r<R;r++){
        float f=warp_reduce_sum<32,true>(a[r]);
        if(!lane)y[row+r]=bias?f+bias[row+r]:f;
    }
}
template<int Q,int NB>
static bool launch(int mode,int rows,const void*w,const void*x,float*y,const float*bias,cudaStream_t stream){
    const block_q8_1 *v=static_cast<const block_q8_1*>(x);
#define CASE(M,W,R,F,C,U) case M: gp104<Q,NB,W,R,F,C,U><<<rows/((C/W)*R),dim3(32,C),0,stream>>>(w,v,y,bias);return true
    switch(mode){
        CASE(11,1,1,true,4,2);
        CASE(12,2,1,true,4,2);
        CASE(13,1,2,true,4,1);
        CASE(14,2,2,true,4,1);
        CASE(15,1,1,true,8,1);
        CASE(16,2,2,true,8,2);
        CASE(17,1,2,true,4,2);
        CASE(18,2,1,true,2,1);
        CASE(19,1,2,true,8,1);
        CASE(20,2,2,true,2,2);
        default:return false;
    }
#undef CASE
}
#include "flat.cuh"
#include "paired.cuh"
bool launch_k(int mode,int type,int k,int rows,const void*w,const void*x,float*y,const float*bias,cudaStream_t stream){
    if(rows<=0||rows%8||(k!=3584&&k!=18944&&k!=4096&&k!=14336)||((uintptr_t)w%16))return false;
    if(type==2 && mode>=21){if(rows%16)return false;return k==3584?pair_launch<112>(mode,rows,w,x,y,bias,stream):k==18944 && pair_launch<592>(mode,rows,w,x,y,bias,stream);}
    if(type==2 || type==8){
        if(k!=3584&&k!=18944)return false;
        if(type==8)return k==3584?simple<8,112>(mode,rows,w,x,y,bias,stream):simple<8,592>(mode,rows,w,x,y,bias,stream);
        return k==3584?simple<2,112>(mode,rows,w,x,y,bias,stream):simple<2,592>(mode,rows,w,x,y,bias,stream);
    }
#define QCASE(Q) case Q: return k==4096?launch<Q,16>(mode,rows,w,x,y,bias,stream):k==14336?launch<Q,56>(mode,rows,w,x,y,bias,stream):k==3584?launch<Q,14>(mode,rows,w,x,y,bias,stream):launch<Q,74>(mode,rows,w,x,y,bias,stream)
    if(type==14&&k==3584)return launch<14,14>(mode,rows,w,x,y,bias,stream);return false;
#undef QCASE
}
