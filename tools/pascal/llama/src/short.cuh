// Special case for a short prefix. One block per query head computes
// scores, softmax and V in one launch. No global partial results.
template<bool quant,int W,int L> __global__ void direct7(Inputs a,float *out,int qstep=0,int mstep=0){
    // Each grid row owns a separate query and its causal mask.
    a.q+=blockIdx.y*qstep;
    a.mask+=blockIdx.y*mstep;
    out+=blockIdx.y*3584;
    const int tid=threadIdx.x, lane=tid%32,warp=tid/32,head=blockIdx.x,h=head/7;
    const int d0=tid%L;
    __shared__ float score[256],maxes[W],den[W],part[W/2][128];
    float2 q[64/L];
    #pragma unroll
    for(int i=0;i<64/L;i++)q[i]=reinterpret_cast<const float2*>(a.q+head*a.qs)[d0+L*i];
    float m=-CUDART_INF_F;
    #pragma unroll 2
    for(int j=tid/L;j<256;j+=W*32/L){
        const unsigned char *p=a.k+h*a.kh+j*a.ks;
        float z=0;
        #pragma unroll
        for(int i=0;i<64/L;i++){
            float2 k=pairval<quant>(p,d0+L*i);
            z+=k.x*q[i].x;z+=k.y*q[i].y;
        }
        z=reduce7<L>(z)*a.scale+__half2float(a.mask[j]);
        if(!d0)score[j]=z;
        m=fmaxf(m,z);
    }
    m=reduce7<32,true>(m);if(!lane)maxes[warp]=m;
    __syncthreads();
    m=reduce7<W,true>(maxes[lane%W]);
    float sum=0;
    for(int j=tid;j<256;j+=W*32){
        float e=m==-CUDART_INF_F?0.f:__expf(score[j]-m);
        sum+=e;score[j]=e;
    }
    sum=reduce7<32>(sum);if(!lane)den[warp]=sum;
    __syncthreads();
    sum=reduce7<W>(den[lane%W]);
    int col=tid%64;
    float2 acc={};
    #pragma unroll 8
    for(int j=tid/64;j<256;j+=W/2){
        float2 v=pairval<quant>(a.v+h*a.vh+j*a.vs,col);
        acc.x+=v.x*score[j];acc.y+=v.y*score[j];
    }
    part[tid/64][2*col]=acc.x;part[tid/64][2*col+1]=acc.y;
    __syncthreads();
    if(tid<128){
        float v=0;
        #pragma unroll
        for(int i=0;i<W/2;i++)v+=part[i][tid];
        out[head*128+tid]=sum>0?v/sum:0;
    }
}
