#pragma once
// Split 40 consecutive Q6_K blocks (four vocabulary rows) into aligned
// low bits, high bits, scales and FP16 factors. 4B uses a copy, 9B restores the device layout at graph boundaries.
template<bool Back,int Group=40> __global__ void plane20(uint4 *data){
    constexpr int W=Group*210/16;
    __shared__ uint4 buf[W];
    data+=blockIdx.x*W;
    for(int i=threadIdx.x;i<W;i+=blockDim.x)buf[i]=data[i];
    __syncthreads();
    auto src=(const unsigned short*)buf;
    auto dst=(unsigned short*)data;
    for(int i=threadIdx.x;i<W*8;i+=blockDim.x){
        int b=i/105,j=i%105;
        int o=j<64?b*64+j:j<96?Group*64+b*32+j-64:j<104?Group*96+b*8+j-96:Group*104+b;
        dst[Back?i:o]=src[Back?o:i];
    }
}
static void plane_layout(void *p,int rows,bool back,cudaStream_t st){
    if(rows%4 || (uintptr_t)p%16)abort();
    if(back)plane20<true><<<rows/4,240,0,st>>>((uint4*)p);
    else plane20<false><<<rows/4,240,0,st>>>((uint4*)p);
    CUDA_CHECK(cudaGetLastError());
}
// Each unsigned six-bit lane is at most 63. Set the guard bits before
// subtracting 32 to avoid cross-byte borrows and obtain signed DP4A lanes.
__device__ __forceinline__ int signed6(unsigned v){
    return int(((v|0x80808080u)-0x20202020u)^0x80808080u);
}
template<int N,int G,int U,bool Plane,bool Signed,int Blocks=10>
__global__ void head20(const block_q6_K *__restrict__ wt,const block_q8_1 *__restrict__ x,int pitch,float *__restrict__ y){
    int lane=threadIdx.x,part=threadIdx.y%2,g=threadIdx.y/2;
    int row=G*blockIdx.x+g,l=lane%16,j=2*l;
    float sum[N]={};
    #pragma unroll U
    for(int b=lane/16+2*part;b<Blocks;b+=4){
        int lo[2],hi[2];const int8_t*sc;float d;
        if constexpr(Plane){
            auto p=(const unsigned char*)wt+(row/4)*(4*Blocks)*210;
            int k=(row%4)*Blocks+b;
            auto a=__ldg((const uint2*)p+16*k+l);
            auto c=__ldg((const uint2*)(p+(4*Blocks)*128)+8*k+4*(l/8)+l%4);
            lo[0]=a.x;lo[1]=a.y;
            hi[0]=int(c.x)>>(2*((l/4)%2));hi[1]=int(c.y)>>(2*((l/4)%2));
            sc=(const int8_t*)(p+(4*Blocks)*192)+16*k;
            d=__half2float(((const half*)(p+(4*Blocks)*208))[k]);
        }else{
            const auto &q=wt[Blocks*row+b];sc=q.scales;d=__half2float(q.d);
            #pragma unroll
            for(int i=0;i<2;i++){
                lo[i]=get_int_b2(q.ql,j+i);
                hi[i]=get_int_b2(q.qh,8*(l/8)+j%8+i)>>(2*((l/4)%2));
            }
        }
        sc+=8*(l/8)+(l%8)/2;
        int v[4];
        #pragma unroll
        for(int i=0;i<2;i++)for(int k=0;k<2;k++)
            v[2*i+k]=signed6(((unsigned(lo[k])>>(4*i))&0x0f0f0f0f)|(((unsigned(hi[k])>>(4*i))<<4)&0x30303030));
        #pragma unroll
        for(int t=0;t<N;t++){
            auto a=x+t*pitch+8*b+4*(l/8)+(l/4)%2;
            int u[4];float dx[2];
            #pragma unroll
            for(int i=0;i<2;i++){
                u[2*i]=get_int_b4(a[2*i].qs,j%8);u[2*i+1]=get_int_b4(a[2*i].qs,j%8+1);
                dx[i]=__low2float(a[2*i].ds);
            }
            if constexpr(Signed){
                float value=0;
                #pragma unroll
                for(int i=0;i<2;i++){
                    int z=ggml_cuda_dp4a(v[2*i],u[2*i],0);
                    z=ggml_cuda_dp4a(v[2*i+1],u[2*i+1],z);
                    value+=dx[i]*(z*int(sc[4*i]));
                }
                sum[t]+=d*value;
            }else sum[t]+=vec_dot_q6_K_q8_1_impl_mmvq(lo,hi,u,sc,d,dx);
        }
    }
    __shared__ float buf[G][N][32];
    if(part)for(int t=0;t<N;t++)buf[g][t][lane]=sum[t];
    __syncthreads();
    if(part)return;
    for(int t=0;t<N;t++){
        float f=warp_reduce_sum<32,true>(sum[t]+buf[g][t][lane]);
        if(!lane)y[t*248320+row]=f;
    }
}
