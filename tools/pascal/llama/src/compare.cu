// Phase 10 vs variants with actual KV reuse.
// Each value and mask is deterministic. Causal rows end at different keys.
#include "reuse.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cstring>
void ok(cudaError_t e){if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e));exit(2);}}
template<class T> T *alloc(size_t n){T *p=nullptr;ok(cudaMalloc(&p,n*sizeof(T)));return p;}
__global__ void init(float *q,half *mask,unsigned char* k,unsigned char* v,int len,int bytes,bool quant,int depth){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<4*3584)q[i]=sinf(i*.031f);
    if(i<4*len)mask[i]=__float2half(i%len<=depth+i/len?0.f:-CUDART_INF_F);
    if(i>=len*4*128)return;
    if(quant){
        int offset=34*(i/32);
        if(i%32==0){
            *reinterpret_cast<half*>(k+offset)=__float2half(.013f);
            *reinterpret_cast<half*>(v+offset)=__float2half(.009f);
        }
        k[offset+2+i%32]=i*23+i/19;v[offset+2+i%32]=i*17+i/29;
    }else{
        reinterpret_cast<half*>(k)[i]=__float2half(cosf(i*.051f));
        reinterpret_cast<half*>(v)[i]=__float2half(sinf(i*.071f));
    }
}
int firstMode,lastMode;
template<bool quant> void run(int depth){
    int len=depth+256,stride=quant?136:256,nt=len/128;
    auto q=alloc<float>(4*3584),out=alloc<float>(4*3584);
    auto k=alloc<unsigned char>(4*stride*len),v=alloc<unsigned char>(4*stride*len);
    auto mask=alloc<half>(4*len);auto buf=alloc<Split>(28*nt*4);
    init<<<len*2,256>>>(q,mask,k,v,len,stride,quant,depth);
    Inputs a{q,k,v,mask,128,4*stride,stride,4*stride,stride,len,.08838835f};
    cudaEvent_t t,u;ok(cudaEventCreate(&t));ok(cudaEventCreate(&u));
    for(int nq=1;nq<=4;nq++){
        std::vector<float> x(nq*3584),y(nq*3584);
        auto launch=[&](int mode){launch11<quant>(mode,a,buf,out,nq,3584,len,nullptr);};
        launch(0);ok(cudaMemcpy(x.data(),out,x.size()*4,cudaMemcpyDeviceToHost));
        for(int mode=firstMode;mode<=lastMode;mode++){
            if(nq==1&&mode>=2&&mode<=5)continue;
            ok(cudaMemset(out,0xff,x.size()*4));
            launch(mode);ok(cudaMemcpy(y.data(),out,y.size()*4,cudaMemcpyDeviceToHost));
            int ne=0;
            for(size_t i=0;i<x.size();i++)if(!std::isfinite(y[i])||memcmp(&x[i],&y[i],4))ne++;
            std::vector<float> times[2];
            for(int pass=0;pass<8;pass++)for(int j=0;j<2;j++){
                int b=(j+pass)%2;
                ok(cudaEventRecord(t));for(int m=0;m<8;m++)launch(b?mode:0);ok(cudaEventRecord(u));ok(cudaEventSynchronize(u));
                float ms;ok(cudaEventElapsedTime(&ms,t,u));if(pass)times[b].push_back(ms*1000/8);
            }
            for(auto &z:times)std::sort(z.begin(),z.end());
            printf("%s %d %d %d %zu %d %.3f %.3f\n",quant?"q8_0":"f16",depth,nq,mode,x.size(),ne,times[0][3],times[1][3]);fflush(stdout);
        }
    }
    ok(cudaEventDestroy(t));ok(cudaEventDestroy(u));
    ok(cudaFree(q));ok(cudaFree(k));ok(cudaFree(v));ok(cudaFree(mask));ok(cudaFree(buf));ok(cudaFree(out));
}
int main(int argc,char **argv){
    firstMode=argc>1?atoi(argv[1]):1;lastMode=argc>2?atoi(argv[2]):13;
    puts("KV depth queries mode floats differences fase10_us test_us");
    for(int d:{8192,16384}){run<false>(d);run<true>(d);}
}
