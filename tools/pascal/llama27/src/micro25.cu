// Independent full-state differential check and CUDA-event microbenchmark.
#include "gdn25.cu"
#include "common-fastdiv.cuh"
#include "common-launch.cuh"
#include "convert.cuh"
#include "native25.cuh"
#include <algorithm>
#include <random>
#include <vector>
#include <cstring>
template<bool Pro> void check(int h,int n){
    int groups=16, size=h*n*128, state=h*128*128, total=size+state;
    float *buf=nullptr;
    int count=3*size+state+2*h*(n+1);
    std::vector<float> vals(count);
    std::mt19937 rng(61+n+h);
    for(auto &x:vals)x=(int(rng()%2049)-1024)*0x1p-16f;
    CUDA_CHECK(cudaMalloc(&buf,4*count));
    CUDA_CHECK(cudaMemcpy(buf,vals.data(),count*4,cudaMemcpyHostToDevice));
    auto q=buf,k=q+size,v=k+size,s=v+size,g=s+state,b=g+h*n,dt=b+h*n,alpha=dt+h;
    // The reference and candidate start from the same immutable state.
    float *ref=nullptr,*test=nullptr;
    float4 *f=nullptr;
    CUDA_CHECK(cudaMalloc(&ref,4*total));
    CUDA_CHECK(cudaMalloc(&test,4*total));
    CUDA_CHECK(cudaMalloc(&f,h*n*sizeof(float4)));
    float scale=1.f/sqrtf(128.f);
    gdn_replay_args r={};
    r.dt=dt;r.a=alpha;r.eps=1.e-6f;r.qk_scale=scale;
    ggml_cuda_gated_delta_net_prologue p={};
    p.dt=dt;p.a=alpha;p.eps=r.eps;p.qk_scale=r.qk_scale;
    const auto magic=init_fastdiv_values(groups),one=init_fastdiv_values(1);
    Layout a{q,k,v,g,b,s,test,test+size,h,groups,n,128,128*groups,128,128*h,1,h};
    auto launch=[&](bool alt){
        if(!alt){
            gated_delta_net_cuda<float,128,false,false,false,4,Pro><<<dim3(h,1,8),dim3(32,4)>>>(
                q,k,v,g,b,s,ref,ref+size,h,n,1,128,128*groups,0,128,128*h,0,1,h,0,magic,one,scale,state,1,r);
        }else{
            if constexpr(Pro)prepare<<<dim3(h,(n+3)/4),dim3(32,4)>>>(a,p,f);
            step<Pro><<<dim3(h,8),dim3(32,4)>>>(a,f,p.qk_scale,scale);
        }
        CUDA_CHECK(cudaGetLastError());
    };
    launch(false);launch(true);
    std::vector<float> x(total),y(total);
    CUDA_CHECK(cudaMemcpy(x.data(),ref,4*total,cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y.data(),test,4*total,cudaMemcpyDeviceToHost));
    for(int i=0;i<total;i++)if(!std::isfinite(x[i])||memcmp(&x[i],&y[i],4)){
        fprintf(stderr,"mismatch %d %d %d at %d: %a %a\n",h,n,Pro,i,x[i],y[i]);exit(2);
    }
    cudaEvent_t start,stop;
    CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));
    float us[2][9];
    for(int i=0;i<9;i++)for(int j=0;j<2;j++){
        int id=j^(i%2);
        CUDA_CHECK(cudaEventRecord(start));
        for(int k=0;k<8;k++)launch(id);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));us[id][i]=ms*125;
    }
    for(auto &t:us)std::sort(t,t+9);
    printf("%d,%d,%d,%d,%.3f,%.3f\n",h,n,Pro,total,us[0][4],us[1][4]);fflush(stdout);
    CUDA_CHECK(cudaEventDestroy(start));CUDA_CHECK(cudaEventDestroy(stop));
    for(float *v:{ref,test,buf})CUDA_CHECK(cudaFree(v));
    CUDA_CHECK(cudaFree(f));
}
int main(){
    puts("heads,tokens,prologue,equal_f32,native_us,phase25_us");
    for(int h:{16,32})for(int n:{32,124,128}){check<false>(h,n);check<true>(h,n);}
}
