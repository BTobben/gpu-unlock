// Reversible permutation of 32 consecutive quant blocks, with no padding.
// Each tile is staged entirely in shared memory before overwriting device data.
template<int Q> constexpr int blocksize= Q==14?210:Q==13?176:Q==12?144:Q==8?34:18;
template<int Q,bool BACK> __global__ void rearrange(uint4 *data){
    constexpr int size=blocksize<Q>, N=32*size/16;
    __shared__ uint4 buf[N];
    data+=blockIdx.x*N;
    for(int i=threadIdx.x;i<N;i+=blockDim.x)buf[i]=data[i];
    __syncthreads();
    auto src=(const unsigned short*)buf;
    auto dst=(unsigned short*)data;
    // Scatter via aligned halfwords. No conversions, including for the scales.
    for(int i=threadIdx.x;i<8*N;i+=blockDim.x){
        int b=i/(size/2), j=i%(size/2), out=0;
        if constexpr(Q==14) {
            if(j<64)out=64*b+j;
            else if(j<96)out=2048+b*32+j-64;
            else if(j<104)out=3072+b*8+j-96;
            else out=3328+b;
        }else if constexpr(Q==12||Q==13) {
            if(j<8)out=2048+(Q==13?512:0)+b*8+j;
            else if(Q==13 && j<24)out=2048+b*16+j-8;
            else {
                int v=j-(size-128)/2;
                out=b*64+v/16*16+(v%8)/2*4+(v%16)/8*2+v%2;
            }
        }else out=j?b*(size/2-1)+j-1:32*(size/2-1)+b;
        dst[BACK?i:out]=src[BACK?out:i];
    }
}
void permute(int type,void*data,int nb,bool back,cudaStream_t st) {
    if(nb%32||((uintptr_t)data%16))abort();
#define PACK(Q) case Q: if(back) rearrange<Q,true><<<nb/32,256,0,st>>>((uint4*)data);else rearrange<Q,false><<<nb/32,256,0,st>>>((uint4*)data); break
    switch(type){PACK(12);PACK(13);PACK(14);PACK(8);PACK(2);default:abort();}
#undef PACK
    CUDA_CHECK(cudaGetLastError());
}
template<int Q> __device__ __forceinline__ float dot6(const void *w,
    const block_q8_1 *x,int b,int lane) {
    auto p=(const unsigned char*)w+(b/32)*(210*32);
    int idx=b%32, i=lane*2;
    uint2 lo=__ldg((const uint2*)p+16*idx+lane);
    uint2 hi=__ldg((const uint2*)(p+4096)+8*idx+4*(lane/8)+lane%4);
    int off=2*((lane/4)%2);
    int l[2]={(int)lo.x,(int)lo.y},h[2]={(int)hi.x>>off,(int)hi.y>>off};
    const int8_t *s=(const int8_t*)(p+6144)+16*idx+8*(lane/8)+(lane%8)/2;
    float d=__half2float(((const half*)(p+6656))[idx]);
    int u[4];float dx[2];
    #pragma unroll
    for(int r=0;r<2;r++){
        auto &a=x[4*(lane/8)+(lane/4)%2+2*r];
        dx[r]=__low2float(a.ds);
        u[2*r]=get_int_b4(a.qs,i%8);
        u[2*r+1]=get_int_b4(a.qs,i%8+1);
    }
    return vec_dot_q6_K_q8_1_impl_mmvq(l,h,u,s,d,dx);
}
