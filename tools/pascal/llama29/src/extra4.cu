// Extra secondary copies for the recurrent output (Q5_K) and the four
// Q4_1 down projections of the pinned 4B model. All original data remain
// available to prefill and any unfused/unsupported paths.
#include "mmvq.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "common-reduce.cuh"
#include "vecdotq.cuh"
#include <dlfcn.h>
#include <unordered_map>
#include <cstring>
static_assert(VDR_Q5_K_Q8_1_MMVQ==2 && VDR_Q4_1_Q8_1_MMVQ==2);
constexpr int R=2560,B5=16*R,B4=288*R;
__global__ void store5(const block_q5_K *w,unsigned char *p){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=B5)return;
    const auto &b=w[i];
    auto lo=(uint2*)p;
    auto hi=(uint2*)(p+B5*128);
    auto sm=(uint32_t*)(p+B5*160);
    for(int j=0;j<4;j++){
        for(int t=0;t<4;t++){
            auto src=(const uint32_t*)b.qs+8*j+t;
            lo[16*i+4*j+t]=make_uint2(src[0],src[4]);
        }
        auto h=(const uint32_t*)b.qh+j;
        hi[4*i+j]=make_uint2(h[0],h[4]);
        auto s=(const uint16_t*)b.scales+(j&1);
        unsigned a=s[0],c=s[2],d=s[4];
        unsigned scale=j<2?a&0x3f3f:(d&0x0f0f)|((a&0xc0c0)>>2);
        unsigned bias=j<2?c&0x3f3f:((d>>4)&0x0f0f)|((c&0xc0c0)>>2);
        sm[4*i+j]=scale|(bias<<16);
    }
    ((half2*)(p+B5*176))[i]=b.dm;
}
__global__ void store41(const block_q4_1 *w,unsigned char *p){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=B4)return;
    auto x=(const unsigned*)w[i].qs;
    ((uint4*)p)[i]=make_uint4(x[0],x[1],x[2],x[3]);
    ((half2*)(p+B4*16))[i]=w[i].dm;
}
// Preserve which of the two warps receives each block, accumulation
// order within every lane, and ggml's exact two-stage reduction.
template<bool Five,int G>
__global__ void extra4(const unsigned char *__restrict__ p,const block_q8_1 *__restrict__ x,float *__restrict__ out){
    int l=threadIdx.x,g=threadIdx.y/2,part=threadIdx.y%2;
    int r=G*blockIdx.x+g,t=part*32+l;
    float sum=0;
    if constexpr(Five){
        int j=(l%16)/4,m=l%4;
        #pragma unroll 2
        for(int b=t/16;b<16;b+=4){
            int i=r*16+b;
            auto lo=__ldcg((const int2*)p+16*i+l%16);
            auto hi=__ldg((const int2*)(p+B5*128)+4*i+m);
            int vl[]={lo.x,lo.y},vh[]={hi.x>>(2*j),hi.y>>(2*j)};
            unsigned sm=__ldg((const unsigned*)(p+B5*160)+4*i+j);
            auto sc=(const uint8_t*)&sm;
            auto dm=((const half2*)(p+B5*176))[i];
            int u[4];float d[2];
            #pragma unroll
            for(int z=0;z<2;z++){
                const auto &a=x[8*b+2*j+z];
                d[z]=__low2float(a.ds);
                u[2*z]=get_int_b4(a.qs,m);u[2*z+1]=get_int_b4(a.qs,m+4);
            }
            sum+=vec_dot_q5_K_q8_1_impl_vmmq(vl,vh,u,sc,sc+2,dm,d);
        }
    }else{
        #pragma unroll 3
        for(int b=t/2;b<288;b+=32){
            int i=r*288+b,k=l%2*2;
            auto v=__ldcg((const int2*)p+2*i+l%2);
            int w[]={v.x,v.y};
            const auto &a=x[b];
            int z[]={get_int_b4(a.qs,k),get_int_b4(a.qs,k+4),get_int_b4(a.qs,k+1),get_int_b4(a.qs,k+5)};
            sum+=vec_dot_q4_1_q8_1_impl<2>(w,z,((const half2*)(p+B4*16))[i],a.ds);
        }
    }
    __shared__ float buf[G][32];
    if(part)buf[g][l]=sum;
    __syncthreads();
    if(part)return;
    auto val=warp_reduce_sum<32,true>(sum+buf[g][l]);
    if(!l)out[r]=val;
}
struct Extra4 {
    std::unordered_map<void*,unsigned char*> table;
    long q5=0,q41=0;
    ~Extra4(){fprintf(stderr,"P21 extra copies=%zu q5=%ld q41=%ld\n",table.size(),q5,q41);}
};
static thread_local Extra4 state4;
void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context &ctx,const ggml_tensor *w,const ggml_tensor *x,
        const ggml_tensor *ids,ggml_tensor *y,const ggml_cuda_mm_fusion_args_host *f){
    static auto ref=reinterpret_cast<decltype(&ggml_cuda_mul_mat_vec_q)>(
            dlsym(RTLD_NEXT,"_Z23ggml_cuda_mul_mat_vec_qR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host"));
    if(!ref)abort();
    int k=w->ne[0];
    bool five=w->type==GGML_TYPE_Q5_K&&k==4096&&strstr(w->name,".ssm_out.weight");
    bool four=w->type==GGML_TYPE_Q4_1&&k==9216&&strstr(w->name,".ffn_down.weight");
    if((!five&&!four)||w->ne[1]!=R||ids||f||x->ne[1]!=1||y->ne[1]!=1||x->type!=GGML_TYPE_F32||y->type!=GGML_TYPE_F32||
       !ggml_is_matrix(w)||!ggml_is_matrix(x)||!ggml_is_matrix(y)||!ggml_is_contiguous(w)||!ggml_is_contiguous(x)||
       !ggml_is_contiguous(y)||k!=x->ne[0]||R!=y->ne[0]||!w->buffer||
       ggml_backend_buffer_get_usage(w->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS)return ref(ctx,w,x,ids,y,f);
    auto st=ctx.stream();
    auto &s=state4;
    auto it=s.table.find(w->data);
    if(it==s.table.end()){
        size_t free,total,bytes=five?B5*180:B4*20;
        CUDA_CHECK(cudaMemGetInfo(&free,&total));
        unsigned char *p=nullptr;
        if(free>=bytes+320*1024*1024){
            CUDA_CHECK(cudaMalloc(&p,bytes));
            if(five)store5<<<B5/128,128,0,st>>>((const block_q5_K*)w->data,p);
            else store41<<<B4/128,128,0,st>>>((const block_q4_1*)w->data,p);
            CUDA_CHECK(cudaGetLastError());
        }
        it=s.table.emplace(w->data,p).first;
    }
    if(!it->second)return ref(ctx,w,x,ids,y,f);
    auto a=(const block_q8_1*)ggml_cuda_convert_lookup(ctx,x,GGML_TYPE_Q8_1);
    ggml_cuda_pool_alloc<char> tmp(ctx.pool());
    if(!a){
        tmp.alloc(k/32*sizeof(block_q8_1));
        quantize_row_q8_1_cuda(x->data,x->type,tmp.get(),k,x->nb[1]/4,x->nb[2]/4,x->nb[3]/4,k,1,1,1,st);
        a=(const block_q8_1*)tmp.get();
    }
    auto out=(float*)y->data;
    if(five){++s.q5;extra4<true,2><<<R/2,dim3(32,4),0,st>>>(it->second,a,out);}
    else{++s.q41;extra4<false,2><<<R/2,dim3(32,4),0,st>>>(it->second,a,out);}
    CUDA_CHECK(cudaGetLastError());
}
