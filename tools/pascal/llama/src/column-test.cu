#include "common-context.cuh"
#include "common-reduce.cuh"
#include "vecdotq.cuh"
#include "flat.cuh"
#include "columns13.cuh"
#include <random>
#include <vector>
#include <cstdio>
static void ok(cudaError_t v){if(v!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(v));exit(2);}}
template<class T> T *alloc13(int n){T *p=nullptr;ok(cudaMalloc(&p,sizeof(T)*n));return p;}
int main(){
    std::mt19937 rand(1389);
    constexpr int pitch=128,size=512*112*18;
    auto w=alloc13<unsigned char>(size);auto x=alloc13<block_q8_1>(4*pitch);
    auto y=alloc13<float>(4*512);
    cudaEvent_t a,b;ok(cudaEventCreate(&a));ok(cudaEventCreate(&b));
    puts("sample columns trial serial_us joint_us bit_equal");
    for(int sample=0;sample<12;sample++){
        std::vector<unsigned char> weights(size);
        std::vector<block_q8_1> activations(4*pitch);
        for(auto &v:weights)v=rand()&255;
        for(int t=0;t<size;t+=576)for(int j=0;j<32;j++)
            ((half*)(&weights[t+512]))[j]=__float2half((int(rand()%256)-128)/2048.f);
        for(auto &v:activations){
            int sum=0;for(auto &u:v.qs){u=int(rand()%255)-127;sum+=u;}
            float d=(rand()%1000+1)/16000.f;v.ds=__floats2half2_rn(d,d*sum);
        }
        ok(cudaMemcpy(w,weights.data(),size,cudaMemcpyHostToDevice));
        ok(cudaMemcpy(x,activations.data(),activations.size()*sizeof(block_q8_1),cudaMemcpyHostToDevice));
        for(int n=2;n<=4;n++){
            auto call=[&](bool joint){
                if(joint)project13(n,w,x,pitch,y,0);
                else for(int t=0;t<n;t++)flat<2,112,1,4,4><<<128,dim3(32,4)>>>(w,x+t*pitch,y+t*512,nullptr);
            };
            std::vector<float> z[2];for(auto &v:z)v.resize(n*512);
            for(int trial=-1;trial<5;trial++){
                float ms[2];
                for(int s=0;s<2;s++){
                    int op=(trial+sample+s+1)%2;
                    ok(cudaMemset(y,255,z[op].size()*4));
                    ok(cudaEventRecord(a));
                    for(int i=0;i<48;i++)call(op);
                    ok(cudaEventRecord(b));ok(cudaEventSynchronize(b));ok(cudaEventElapsedTime(&ms[op],a,b));
                    ok(cudaMemcpy(z[op].data(),y,z[op].size()*4,cudaMemcpyDeviceToHost));
                }
                for(int j=0;j<n*512;j++)if(!std::isfinite(z[1][j])||memcmp(&z[0][j],&z[1][j],4))return 4;
                if(trial>=0)printf("%d %d %d %.5f %.5f 1\n",sample,n,trial,ms[0]*1000/48,ms[1]*1000/48);
            }
        }
    }
    ok(cudaFree(x));ok(cudaFree(y));ok(cudaFree(w));ok(cudaEventDestroy(a));ok(cudaEventDestroy(b));
}
