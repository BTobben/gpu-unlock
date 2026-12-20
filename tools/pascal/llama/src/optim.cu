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

// Stage the Q8_1 activation once in lane order, with aligned 16-byte reads.
// Each consecutive pair of lanes reads one Q4 block for each of two rows.
// Each column keeps the phase-8 DP4A and floating point reduction order.
__global__ void order9(const block_q8_1 *x,int k,int pitch,int count,int4 *q,float2 *sc){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=count)return;
    const auto &v=x[(i/k)*pitch+i%k];
    float2 d=__half22float2(v.ds);
    sc[i]=make_float2(d.x,4.0f*d.y);
    #pragma unroll
    for(int j=0;j<2;j++){
        int l=j*2;
        q[2*i+j]=make_int4(get_int_b4(v.qs,l),get_int_b4(v.qs,l+4),get_int_b4(v.qs,l+1),get_int_b4(v.qs,l+5));
    }
}
__device__ __forceinline__ float dot9(int a,int b,int4 q,float2 s){
    int z=ggml_cuda_dp4a(a&0x0f0f0f0f,q.x,0);
    z=ggml_cuda_dp4a((a>>4)&0x0f0f0f0f,q.y,z);
    z=ggml_cuda_dp4a(b&0x0f0f0f0f,q.z,z);
    z=ggml_cuda_dp4a((b>>4)&0x0f0f0f0f,q.w,z);
    return z*s.x-s.y;
}
template<int K,int N,int C,int U,bool CG>
__global__ void twin9(const unsigned char *__restrict__ w,const int4 *__restrict__ q,
        const float2 *__restrict__ sc,float *__restrict__ y,int rows){
    int lane=threadIdx.x,part=threadIdx.y%2,g=threadIdx.y/2;
    int row=blockIdx.x*C+2*g;
    const auto *base=w+row*K*18;
    float2 sum[N]={};
    #pragma unroll U
    for(int j=0;j<K;j+=32){
        int b=j+part*16+lane/2;
        if(b>=K)continue;
        int idx=2*b+lane%2;
        const int4 *p=(const int4*)base+idx;
        int4 a=CG?__ldcg(p):__ldg(p);
        float2 d=__half22float2(((const half2*)(base+K*32))[b]);
        #pragma unroll
        for(int t=0;t<N;t++){
            int4 v=__ldg(q+2*t*K+idx);
            float2 s=__ldg(sc+t*K+b);
            sum[t].x+=d.x*dot9(a.x,a.y,v,s);
            sum[t].y+=d.y*dot9(a.z,a.w,v,s);
        }
    }
    __shared__ float2 buf[C/2][N][32];
    if(part)for(int t=0;t<N;t++)buf[g][t][lane]=sum[t];
    __syncthreads();
    if(part)return;
    #pragma unroll
    for(int t=0;t<N;t++){
        float2 v=buf[g][t][lane];
        float a=warp_reduce_sum<32,true>(sum[t].x+v.x);
        float b=warp_reduce_sum<32,true>(sum[t].y+v.y);
        if(!lane)((float2*)(y+t*rows))[row/2]=make_float2(a,b);
    }
}
template<int K,int N>
static void run9(int m,int rows,const unsigned char*w,const block_q8_1*v,int pitch,
                 float*y,void*scratch,cudaStream_t st){
    auto q=(int4*)scratch;auto s=(float2*)(q+2*K*N);
    if(m>=3)order9<<<(K*N+127)/128,128,0,st>>>(v,K,pitch,K*N,q,s);
#define M(C,U,L) twin9<K,N,C,U,L><<<rows/C,dim3(32,C),0,st>>>(w,q,s,y,rows)
    switch(m){
        case 1:twin8<K,N,8,false><<<rows/8,dim3(32,8),0,st>>>(w,nullptr,v,pitch,y,rows);break;
        case 2:twin8<K,N,2,false><<<rows/2,dim3(32,2),0,st>>>(w,nullptr,v,pitch,y,rows);break;
        case 3:M(4,1,false);break;
        case 4:M(4,2,false);break;
        case 5:M(4,2,true);break;
        case 6:M(8,2,false);break;
        case 7:M(2,2,true);break;
        case 8:M(4,4,false);break;
        default:abort();
    }
#undef M
}
void launch9(int m,int k,int rows,int n,const void *weights,const void *x,int pitch,float*y,void*scratch,cudaStream_t st){
    if(!m){launch8(7,k,rows,n,weights,nullptr,x,pitch,y,st);return;}
    auto w=(const unsigned char*)weights;auto v=(const block_q8_1*)x;
#define Q(C,R,U,B,L) head8<C,R,U,B,L><<<rows/((C/2)*R),dim3(32,C),0,st>>>(w,v,pitch,y)
#define V(B) case B: if(rows==152064){switch(m){case 1:Q(4,2,1,B,false);break;case 2:Q(8,1,1,B,false);break;case 3:Q(4,1,2,B,false);break;case 4:Q(2,2,1,B,true);break;default:abort();}}else if(k==3584)run9<112,B>(m,rows,w,v,pitch,y,scratch,st);else if(k==18944)run9<592,B>(m,rows,w,v,pitch,y,scratch,st);else abort();return
    switch(n){V(2);V(3);V(4);default:abort();}
#undef Q
#undef V
}
