#include "common-context.cuh"
#include "common-reduce.cuh"
#include "vecdotq.cuh"
#include "unary.cuh"

// Twin Q4_0 rows in the phase-7 layout. With FUSE, consume the same
// activation once for up and gate and immediately emit SiLU(gate)*up.
// With COLS > 1, reuse each weight for every speculative input column.
template<int K,int COLS,int CTA,bool FUSE>
__global__ void twin8(const unsigned char *__restrict__ up,const unsigned char *__restrict__ gate,
                       const block_q8_1 *__restrict__ x,int pitch,float *__restrict__ y,int rows){
    int lane=threadIdx.x,part=threadIdx.y%2,group=threadIdx.y/2;
    int row=blockIdx.x*CTA+group*2;
    constexpr int R=FUSE?4:2;
    float sum[COLS][R]={};
    #pragma unroll 2
    for(int j=0;j<K;j+=32){
        int b=j+part*16+lane/2;
        if(b>=K)continue;
        int4 a[R/2];float2 d[R/2];
        #pragma unroll
        for(int p=0;p<R/2;p++){
            auto base=(p?gate:up)+row*K*18;
            a[p]=__ldg((const int4*)base+2*b+lane%2);
            d[p]=__half22float2(((const half2*)(base+K*32))[b]);
        }
        #pragma unroll
        for(int t=0;t<COLS;t++){
            auto &v=x[pitch*t+b];int l=2*(lane%2);
            int z[]={get_int_b4(v.qs,l),get_int_b4(v.qs,l+4),get_int_b4(v.qs,l+1),get_int_b4(v.qs,l+5)};
            #pragma unroll
            for(int p=0;p<R/2;p++){
                int vl[]={a[p].x,a[p].y},vr[]={a[p].z,a[p].w};
                sum[t][2*p]+=vec_dot_q4_0_q8_1_impl<2>(vl,z,d[p].x,v.ds);
                sum[t][2*p+1]+=vec_dot_q4_0_q8_1_impl<2>(vr,z,d[p].y,v.ds);
            }
        }
    }
    __shared__ float scratch[CTA/2][COLS][R][32];
    if(part)for(int t=0;t<COLS;t++)for(int r=0;r<R;r++)scratch[group][t][r][lane]=sum[t][r];
    __syncthreads();
    if(part)return;
    #pragma unroll
    for(int t=0;t<COLS;t++){
        #pragma unroll
        for(int r=0;r<R;r++)sum[t][r]=warp_reduce_sum<32,true>(sum[t][r]+scratch[group][t][r][lane]);
        if(!lane)for(int r=0;r<2;r++){
            float z=sum[t][r];
            if constexpr(FUSE)z=ggml_cuda_op_silu_single(sum[t][r+2])*z;
            y[t*rows+row+r]=z;
        }
    }
}

// Q6_K head. Each lane maintains exactly the original two integer sums.
// Share the signed zero-point correction across rows. The tensor is not
// requantized and each row retains its original floating point summation order.
template<int C,int R,int U,int N,bool CG>
__global__ void head8(const unsigned char *__restrict__ w,const block_q8_1 *__restrict__ x,
                      int pitch,float *__restrict__ y){
    const int lane=threadIdx.x,i=lane%16,part=threadIdx.y%2,group=threadIdx.y/2;
    int row=(blockIdx.x*(C/2)+group)*R;
    float acc[N][R]={};
    #pragma unroll U
    for(int k=lane/16+2*part;k<14;k+=4){
        int u[N][2][2],corr[N][2];float dx[N][2];
        #pragma unroll
        for(int t=0;t<N;t++){
            #pragma unroll
            for(int a=0;a<2;a++){
                const auto &v=x[t*pitch+8*k+4*(i/8)+(i/4)%2+2*a];
                dx[t][a]=__low2float(v.ds);
                int l=i%4*2;
                u[t][a][0]=get_int_b4(v.qs,l);u[t][a][1]=get_int_b4(v.qs,l+1);
                int v0=ggml_cuda_dp4a(0xe0e0e0e0,u[t][a][0],0);
                corr[t][a]=ggml_cuda_dp4a(0xe0e0e0e0,u[t][a][1],v0);
            }
        }
        #pragma unroll
        for(int r=0;r<R;r++){
            int b=(row+r)*14+k,idx=b%32;
            auto p=w+(b/32)*6720;
            auto pl=(const uint2*)p+16*idx+i;
            auto ph=(const uint2*)(p+4096)+8*idx+4*(i/8)+i%4;
            uint2 lo=CG?__ldcg(pl):__ldg(pl),hi=CG?__ldcg(ph):__ldg(ph);
            int sh=2*((i/4)%2);
            const signed char *s=(const signed char*)(p+6144)+16*idx+8*(i/8)+(i%8)/2;
            float d=__half2float(((const half*)(p+6656))[idx]);
            float val[N]={};
            #pragma unroll
            for(int a=0;a<2;a++){
                int l0=((lo.x>>(4*a))&0x0f0f0f0f)|(((hi.x>>(sh+4*a))<<4)&0x30303030);
                int l1=((lo.y>>(4*a))&0x0f0f0f0f)|(((hi.y>>(sh+4*a))<<4)&0x30303030);
                #pragma unroll
                for(int t=0;t<N;t++){
                    int z=ggml_cuda_dp4a(l0,u[t][a][0],corr[t][a]);
                    z=ggml_cuda_dp4a(l1,u[t][a][1],z);
                    val[t]+=dx[t][a]*(z*(int)s[4*a]);
                }
            }
            #pragma unroll
            for(int t=0;t<N;t++)acc[t][r]+=d*val[t];
        }
    }
    __shared__ float temp[C/2][N][R][32];
    if(part)for(int t=0;t<N;t++)for(int r=0;r<R;r++)temp[group][t][r][lane]=acc[t][r];
    __syncthreads();
    if(part)return;
    #pragma unroll
    for(int t=0;t<N;t++){
        #pragma unroll
        for(int r=0;r<R;r++){
            float f=warp_reduce_sum<32,true>(acc[t][r]+temp[group][t][r][lane]);
            if(!lane)y[t*152064+row+r]=f;
        }
    }
}
void launch8(int op,int k,int rows,int n,const void *weights,const void *gw,const void *x,int pitch,float *y,cudaStream_t st){
    auto w=(const unsigned char*)weights,g=(const unsigned char*)gw;auto v=(const block_q8_1*)x;
#define H(C,R,U,N,L) head8<C,R,U,N,L><<<rows/((C/2)*R),dim3(32,C),0,st>>>(w,v,pitch,y)
    if(rows==152064&&k==3584){
        if(n==2){H(4,1,1,2,false);return;}
        if(n==3){H(4,1,1,3,false);return;}
        if(n==4){H(4,1,1,4,false);return;}
        switch(op){
            case 1:H(4,2,1,1,false);return;
            case 2:H(8,2,1,1,false);return;
            case 3:H(4,2,2,1,false);return;
            case 4:H(4,2,1,1,true);return;
            case 5:H(8,2,2,1,true);return;
            case 6:H(4,1,4,1,false);return;
            case 7:H(4,4,1,1,false);return;
            case 8:H(2,2,2,1,true);return;
            default:abort();
        }
    }
#undef H
#define T(D,N,C,F) twin8<D,N,C,F><<<rows/C,dim3(32,C),0,st>>>(w,g,v,pitch,y,rows)
    if(g&&n==1&&k==3584&&rows==18944){
        if(op==2){T(112,1,8,true);}else{T(112,1,4,true);}return;
    }
#define CASE(N) case N:if(k==3584){T(112,N,4,false);}else if(k==18944){T(592,N,4,false);}else abort();return
    switch(n){CASE(2);CASE(3);CASE(4);default:abort();}
#undef CASE
#undef T
}
