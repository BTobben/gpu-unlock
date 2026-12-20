// Directly reuse b13525's F32 tile routine. Interpret the seven heads
// belonging to one KV group as seven columns with a common causal mask.
// 4 pairs per group (last column suppressed), exactly eight partitions.
#include "fattn-tile.cuh"
__global__ void order15(const float *src,float *dst){
    int i=blockIdx.x;
    dst[i*128+threadIdx.x]=src[(i%7*4+i/7)*128+threadIdx.x];
}
static void pair15(ggml_backend_cuda_context &ctx,View15 a,int n,float* dst){
    auto st=ctx.stream();
    ggml_cuda_pool_alloc<float> buf(ctx.pool(),28*8*130+3584);
    float *out=buf.get();auto meta=(float2*)(out+28*8*128);float *tmp=out+28*8*130;
    for(int t=0;t<n;t++){
        flash_attn_tile<128,128,2,1,false,false,GGML_TYPE_F16,GGML_TYPE_F16,false>
            <<<dim3(4,8,4),dim3(32,4),0,st>>>((const float2*)(a.q+t*a.qs),
            (const char*)a.k,(const char*)a.v,a.mask+t*a.ms,nullptr,nullptr,nullptr,out,meta,
            a.scale,0.f,1.f,1.f,4,0.f,128,init_fastdiv_values(7),4,1,a.qh/2,7*a.qh/2,0,
            128,a.len,4,1,a.ks/2,a.kh/2,0,a.vs/2,a.vh/2,0,1,1,1,0,0,0,fattn_bias_indexed{});
        launch_fattn_combine_results<128>(ggml_cuda_kernel_launch_params(dim3(7,4),dim3(128),8*sizeof(float2),st),
            out,meta,tmp,8);
        order15<<<28,128,0,st>>>(tmp,dst+t*3584);
    }
    CUDA_CHECK(cudaGetLastError());
}
