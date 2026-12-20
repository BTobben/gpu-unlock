#pragma once
// The small proposal model stays in native Q4_0 layout. Share weights
// for the two inputs that follow a successful prediction. No target data.
template<int K,int N,int R> __global__ void proposal18(const block_q4_0* __restrict__ w,
        const block_q8_1* __restrict__ x,int pitch,float* __restrict__ y,int rows){
    int lane=threadIdx.x, row=blockIdx.x*R+threadIdx.y;
    float sum[N]={};
    #pragma unroll 2
    for(int b=lane/2;b<K;b+=16){
        int l=(lane%2)*2;
        auto &q=w[row*K+b];
        int v[2]={get_int_b2(q.qs,l),get_int_b2(q.qs,l+1)};
        float d=__half2float(q.d);
        #pragma unroll
        for(int t=0;t<N;t++){
            auto &a=x[t*pitch+b];
            int z[4]={get_int_b4(a.qs,l),get_int_b4(a.qs,l+4),get_int_b4(a.qs,l+1),get_int_b4(a.qs,l+5)};
            sum[t]+=vec_dot_q4_0_q8_1_impl<2>(v,z,d,a.ds);
        }
    }
    #pragma unroll
    for(int t=0;t<N;t++){
        float f=warp_reduce_sum<32,true>(sum[t]);
        if(!lane)y[t*rows+row]=f;
    }
}
