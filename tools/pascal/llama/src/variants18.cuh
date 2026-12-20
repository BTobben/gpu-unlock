#pragma once
// Split 56 consecutive Q6_K blocks (four vocabulary rows) into aligned
// low bits, high bits, scales and FP16 factors. No extra storage in VRAM.
template<bool Back> __global__ void plane18(uint4 *data){
    constexpr int W=56*210/16;
    __shared__ uint4 buf[W];
    data+=blockIdx.x*W;
    for(int i=threadIdx.x;i<W;i+=blockDim.x)buf[i]=data[i];
    __syncthreads();
    auto src=(const unsigned short*)buf;
    auto dst=(unsigned short*)data;
    for(int i=threadIdx.x;i<W*8;i+=blockDim.x){
        int b=i/105,j=i%105;
        int o=j<64?b*64+j:j<96?56*64+b*32+j-64:j<104?56*96+b*8+j-96:56*104+b;
        dst[Back?i:o]=src[Back?o:i];
    }
}
static void plane_layout(void *p,int rows,bool back,cudaStream_t st){
    if(rows%4 || (uintptr_t)p%16)abort();
    if(back)plane18<true><<<rows/4,256,0,st>>>((uint4*)p);
    else plane18<false><<<rows/4,256,0,st>>>((uint4*)p);
    CUDA_CHECK(cudaGetLastError());
}
// Each unsigned six-bit lane is at most 63. Set the guard bits before
// subtracting 32 to avoid cross-byte borrows and obtain signed DP4A lanes.
__device__ __forceinline__ int signed6(unsigned v){
    return int(((v|0x80808080u)-0x20202020u)^0x80808080u);
}
template<int N,int G,int U,bool Plane,bool Signed>
__global__ void head18(const block_q6_K *__restrict__ wt,const block_q8_1 *__restrict__ x,int pitch,float *__restrict__ y){
    int lane=threadIdx.x,part=threadIdx.y%2,g=threadIdx.y/2;
    int row=G*blockIdx.x+g,l=lane%16,j=2*l;
    float sum[N]={};
    #pragma unroll U
    for(int b=lane/16+2*part;b<14;b+=4){
        int lo[2],hi[2];const int8_t*sc;float d;
        if constexpr(Plane){
            auto p=(const unsigned char*)wt+(row/4)*56*210;
            int k=(row%4)*14+b;
            auto a=__ldg((const uint2*)p+16*k+l);
            auto c=__ldg((const uint2*)(p+56*128)+8*k+4*(l/8)+l%4);
            lo[0]=a.x;lo[1]=a.y;
            hi[0]=int(c.x)>>(2*((l/4)%2));hi[1]=int(c.y)>>(2*((l/4)%2));
            sc=(const int8_t*)(p+56*192)+16*k;
            d=__half2float(((const half*)(p+56*208))[k]);
        }else{
            const auto &q=wt[14*row+b];sc=q.scales;d=__half2float(q.d);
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
        if(!lane)y[t*152064+row]=f;
    }
}
template<int K,int N> static void matrix18(int mode,int rows,const void*w,const block_q8_1*x,int pitch,float*y,cudaStream_t st){
#define MAT18(G,U,C) mat14<K,N,G,U,C><<<rows/(4*G),dim3(32,2*G),0,st>>>((const unsigned char*)w,x,pitch,y,rows)
    switch(mode){
        case 0:if constexpr(K==112)MAT18(2,2,true);else MAT18(1,2,true);break;
        case 1:MAT18(1,1,true);break;
        case 2:MAT18(1,4,true);break;
        case 3:MAT18(2,1,true);break;
        case 4:MAT18(2,4,true);break;
        case 5:MAT18(4,2,true);break;
        case 6:MAT18(4,4,true);break;
        case 7:MAT18(2,2,false);break;
        case 8:MAT18(1,2,false);break;
        default:abort();
    }
#undef MAT18
}
template<int N> static void vocab18(int mode,int rows,const void*w,const block_q8_1*x,int pitch,float*y,cudaStream_t st){
#define HEAD18(G,U,P,S) head18<N,G,U,P,S><<<rows/G,dim3(32,2*G),0,st>>>((const block_q6_K*)w,x,pitch,y)
    switch(mode){
        case 0:head15<N><<<rows/2,dim3(32,4),0,st>>>((const block_q6_K*)w,x,pitch,y);break;
        case 1:HEAD18(2,2,false,true);break;
        case 2:HEAD18(4,4,false,true);break;
        case 3:HEAD18(1,1,false,true);break;
        case 4:HEAD18(2,2,true,false);break;
        case 5:HEAD18(1,1,true,true);break;
        case 6:HEAD18(2,2,true,true);break;
        case 7:HEAD18(4,2,true,true);break;
        case 8:HEAD18(2,4,true,true);break;
        default:abort();
    }
#undef HEAD18
}
