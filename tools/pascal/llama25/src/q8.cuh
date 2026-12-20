// Gemma tied output. Separate the half scales from each row of 48 Q8_0 blocks.
// Two warps per row, unchanged lane assignment and floating-point reduction.
__global__ void store8(const block_q8_0 *w, unsigned char *dst, int rows) {
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=rows*48)return;
    ((half*)(dst+size_t(rows)*1536))[b]=w[b].d;
    #pragma unroll
    for(int j=0;j<8;++j)((int*)dst)[8*b+j]=get_int_b2(w[b].qs,j);
}
template<int R> __global__ void head8(const unsigned char *__restrict__ w,const block_q8_1 *__restrict__ x,
                                      float *__restrict__ out,int rows) {
    int lane=threadIdx.x,part=threadIdx.y%2,g=threadIdx.y/2;
    int row=R*blockIdx.x+g;
    const half *d=(const half*)(w+size_t(rows)*1536);
    float sum=0;
    #pragma unroll
    for(int b=lane/4+part*8;b<48;b+=16){
        int j=lane%4, idx=row*48+b;
        int2 vv=__ldg((const int2*)w+4*idx+j);
        int v[2]={vv.x,vv.y};
        int u[2]={get_int_b4(x[b].qs,2*j),get_int_b4(x[b].qs,2*j+1)};
        sum+=vec_dot_q8_0_q8_1_impl<float,2>(v,u,d[idx],__low2half(x[b].ds));
    }
    __shared__ float buf[R][32];
    if(part)buf[g][lane]=sum;
    __syncthreads();
    if(part)return;
    float z=warp_reduce_sum<32,true>(sum+buf[g][lane]);
    if(!lane)out[row]=z;
}
