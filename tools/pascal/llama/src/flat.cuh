// Q4_0 and Q8_0 use 32 weights per scale. Preserve b13525 two-warp sums.
template<int Q,int NB,int R,int C,int UNROLL>
__global__ void flat(const unsigned char *__restrict__ w,const block_q8_1 *__restrict__ x,
                      float *__restrict__ y,const float *__restrict__ bias) {
    constexpr int L=Q==8?4:2, step=32/L, bytes=8*L;
    int lane=threadIdx.x, row=(blockIdx.x*C+threadIdx.y)*R;
    int l=lane%L;
    float sum[2][R]={};
    #pragma unroll UNROLL
    for(int j=0;j<NB;j+=2*step){
        #pragma unroll
        for(int p=0;p<2;p++){
            int b=j+p*step+lane/L;
            if(b>=NB)continue;
            const auto &a=x[b];
            int u[]={get_int_b4(a.qs,2*l),get_int_b4(a.qs,2*l+1)};
            #pragma unroll
            for(int r=0;r<R;r++){
                int idx=(row+r)*NB+b;
                const auto *tile=w+(idx/32)*(bytes+2)*32;
                int i=idx%32;
                int2 val=__ldg((const int2*)tile+i*L+l);
                float d=__half2float(((const half*)(tile+bytes*32))[i]);
                int v[]={val.x,val.y};
                if constexpr(Q==8)sum[p][r]+=vec_dot_q8_0_q8_1_impl<float,2>(v,u,d,__low2float(a.ds));
                else {
                    int z[]={u[0],get_int_b4(a.qs,2*l+4),u[1],get_int_b4(a.qs,2*l+5)};
                    sum[p][r]+=vec_dot_q4_0_q8_1_impl<2>(v,z,d,a.ds);
                }
            }
        }
    }
    #pragma unroll
    for(int r=0;r<R;r++){
        float f=warp_reduce_sum<32,true>(sum[0][r]+sum[1][r]);
        if(!lane)y[row+r]=bias?f+bias[row+r]:f;
    }
}
template<int Q,int NB> static bool simple(int mode,int rows,const void*w,const void*x,float*y,const float*bias,cudaStream_t str){
#define F(M,R,C,U) case M: flat<Q,NB,R,C,U><<<rows/(C*R),dim3(32,C),0,str>>>((const unsigned char*)w,(const block_q8_1*)x,y,bias);return true
    switch(mode){
        F(11,1,4,1);F(12,1,4,2);F(13,1,4,4);F(14,2,4,1);F(15,2,4,2);
        F(16,2,4,4);F(17,1,8,2);F(18,2,8,2);F(19,1,2,2);F(20,2,2,2);
        default:return false;
    }
#undef F
}
