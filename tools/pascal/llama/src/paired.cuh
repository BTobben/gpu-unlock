// Q4_0: join the two aligned row fragments needed by one lane. Preserve the
// two original partial sums, all input bytes and the warp reduction order.
template<int N,bool reverse>
__global__ void pairing(uint4 *data){
    constexpr int n=36*N/16;
    __shared__ uint4 buf[n];
    data+=blockIdx.x*n;
    for(int i=threadIdx.x;i<n;i+=blockDim.x)buf[i]=data[i];
    __syncthreads();
    auto src=(const unsigned short*)buf;
    auto dst=(unsigned short*)data;
    for(int i=threadIdx.x;i<18*N;i+=blockDim.x){
        int r=i/(9*N),b=(i/9)%N,j=i%9-1;
        int out=j<0?16*N+2*b+r:16*b+8*(j/4)+r*4+(j%4);
        dst[reverse?i:out]=src[reverse?out:i];
    }
}
void permute_pair(void*data,int nb,int k,bool back,cudaStream_t st) {
    if((k!=3584&&k!=18944)||nb%(2*(k/32))||((uintptr_t)data%16))abort();
#define PACKPAIR(N) if(back)pairing<N,true><<<nb/(2*N),256,0,st>>>((uint4*)data);else pairing<N,false><<<nb/(2*N),256,0,st>>>((uint4*)data)
    if(k==3584){PACKPAIR(112);}else{PACKPAIR(592);}
#undef PACKPAIR
    CUDA_CHECK(cudaGetLastError());
}
template<int N,int C,int U,int W,bool stream_load>
__global__ void pairmv(const unsigned char *__restrict__ w,const block_q8_1 *__restrict__ x,
                       float *__restrict__ y,const float *__restrict__ bias){
    int lane=threadIdx.x,group=threadIdx.y/W,part=threadIdx.y%W;
    int row=2*(blockIdx.x*(C/W)+group);
    const auto* base=w+row*N*18;
    float sum[2/W][2]={};
    #pragma unroll U
    for(int j=0;j<N;j+=32){
        #pragma unroll
        for(int p=0;p<2/W;p++){
            int b=j+(p+part)*16+lane/2;
            if(b>=N)continue;
            const auto* v=(const int4*)base+2*b+(lane%2);
            int4 a=stream_load?__ldcg(v):__ldg(v);
            float2 d=__half22float2(((const half2*)(base+N*32))[b]);
            int l=2*(lane%2);
            auto &t=x[b];
            int z[]={get_int_b4(t.qs,l),get_int_b4(t.qs,l+4),get_int_b4(t.qs,l+1),get_int_b4(t.qs,l+5)};
            int vl[]={a.x,a.y},vr[]={a.z,a.w};
            sum[p][0]+=vec_dot_q4_0_q8_1_impl<2>(vl,z,d.x,t.ds);
            sum[p][1]+=vec_dot_q4_0_q8_1_impl<2>(vr,z,d.y,t.ds);
        }
    }
    if constexpr(W==2){
        __shared__ float2 scratch[C/2][32];
        if(part)scratch[group][lane]=make_float2(sum[0][0],sum[0][1]);
        __syncthreads();
        if(part)return;
        sum[0][0]+=scratch[group][lane].x;
        sum[0][1]+=scratch[group][lane].y;
    }else{
        sum[0][0]+=sum[1][0];sum[0][1]+=sum[1][1];
    }
    #pragma unroll
    for(int r=0;r<2;r++){
        float f=warp_reduce_sum<32,true>(sum[0][r]);
        if(!lane)y[row+r]=bias?f+bias[row+r]:f;
    }
}
template<int NB> bool pair_launch(int mode,int rows,const void*w,const void*x,float*y,const float*bias,cudaStream_t str){
#define P(M,C,U,W,L) case M: pairmv<NB,C,U,W,L><<<rows/(C/W*2),dim3(32,C),0,str>>>((const unsigned char*)w,(const block_q8_1*)x,y,bias);return true
    switch(mode){
        P(21,2,1,1,false);P(22,4,1,1,false);P(23,4,2,1,false);P(24,4,4,1,false);
        P(25,2,2,1,false);P(26,8,2,1,false);P(27,8,4,1,false);P(28,4,2,2,false);
        P(29,8,2,2,false);P(30,4,4,2,false);P(31,2,2,1,true);P(32,4,2,1,true);
        P(33,8,4,1,true);P(34,4,2,2,true);P(35,8,2,2,true);P(36,4,4,2,true);
        default:return false;
    }
#undef P
}
