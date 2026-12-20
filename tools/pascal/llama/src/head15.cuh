// Q6_K output is kept in GGUF order. One pair of warps computes one
// vocabulary row. The same unpacked weight fragments feed N positions.
template<int N> __global__ void head15(const block_q6_K *__restrict__ w,
        const block_q8_1 *__restrict__ x,int pitch,float *__restrict__ y){
    static_assert(QI6_K==32 && QI8_1==8 && QR6_K==2 && VDR_Q6_K_Q8_1_MMVQ==2);
    int lane=threadIdx.x,part=threadIdx.y%2,g=threadIdx.y/2;
    int row=2*blockIdx.x+g,l=lane%16,j=2*l;
    float sum[N]={};
    #pragma unroll 2
    for(int b=lane/16+2*part;b<14;b+=4){
        const auto &q=w[14*row+b];
        int lo[2],hi[2];const int8_t*sc=q.scales+8*(l/8)+(l%8)/2;
        float d=__half2float(q.d);
        #pragma unroll
        for(int i=0;i<2;i++){
            lo[i]=get_int_b2(q.ql,j+i);
            hi[i]=get_int_b2(q.qh,8*(l/8)+j%8+i)>>(2*((l/4)%2));
        }
        #pragma unroll
        for(int t=0;t<N;t++){
            const auto *a=x+t*pitch+8*b+4*(l/8)+(l/4)%2;
            int u[4];float dx[2];
            #pragma unroll
            for(int i=0;i<2;i++){
                u[2*i]=get_int_b4(a[2*i].qs,j%8);u[2*i+1]=get_int_b4(a[2*i].qs,j%8+1);
                dx[i]=__low2float(a[2*i].ds);
            }
            sum[t]+=vec_dot_q6_K_q8_1_impl_mmvq(lo,hi,u,sc,d,dx);
        }
    }
    __shared__ float buf[2][N][32];
    if(part)for(int t=0;t<N;t++)buf[g][t][lane]=sum[t];
    __syncthreads();
    if(part)return;
    for(int t=0;t<N;t++){
        float f=warp_reduce_sum<32,true>(sum[t]+buf[g][t][lane]);
        if(!lane)y[t*152064+row]=f;
    }
}
