#include <cuda_runtime.h>
#include <math_constants.h>
#include "group.cuh"
#include <vector>
#include <cstdio>
#include <random>
#include <algorithm>
#include <cmath>
#include <cstring>
#define CK(x) do{auto e=(x);if(e!=cudaSuccess){fprintf(stderr,"line %d %s\n",__LINE__,cudaGetErrorString(e));exit(2);}}while(0)
template<class T> T *upload(std::vector<T> &a){T *p;CK(cudaMalloc(&p,a.size()*sizeof(T)));CK(cudaMemcpy(p,a.data(),a.size()*sizeof(T),cudaMemcpyHostToDevice));return p;}
int main(){
    std::mt19937 rand(70061);
    printf("cache,length,valid,mode,round,us,max_abs,rmse\n");
    for(bool quant:{false,true})for(int n:{256,8448,16640}){
        int bytes=quant?136:256;
        int valid=n-191; // includes completely masked splits
        std::vector<unsigned char> k(n*4*bytes),v(k.size());
        std::vector<float> q(28*128),out(q.size());
        std::vector<half> mask(n);
        for(int i=0;i<n;i++)mask[i]=__float2half(i<valid?(i%23==0?-1.f:0.f):-INFINITY);
        for(auto &x:q)x=(int(rand()%20001)-10000)*.0002f;
        for(auto *t:{&k,&v}){
            if(quant)for(int j=0;j<t->size();j+=34){
                half d=__float2half(.003f+rand()%100*.0001f);
                memcpy(t->data()+j,&d,2);
                for(int l=2;l<34;l++)(*t)[j+l]=rand()%255;
            }else for(int j=0;j<t->size();j+=2){
                half f=__float2half((int(rand()%20001)-10000)*.0001f);memcpy(t->data()+j,&f,2);
            }
        }
        auto read=[&](const unsigned char*p,int d){
            half f;if(quant){p+=d/32*34;memcpy(&f,p,2);return float(f)*float(((const signed char*)p)[2+d%32]);}
            memcpy(&f,p+2*d,2);return float(f);
        };
        float scale=1.f/sqrtf(128.f);
        std::vector<double> ref(q.size());
        for(int h=0;h<28;h++){
            double sum=0;
            for(int j=0;j<valid;j++){
                int pos=(4*j+h/7)*bytes;double dot=0;
                for(int d=0;d<128;d++)dot+=double(read(k.data()+pos,d))*q[h*128+d];
                double f=exp(dot*scale+float(mask[j]));sum+=f;
                for(int d=0;d<128;d++)ref[h*128+d]+=f*read(v.data()+pos,d);
            }
            for(int d=0;d<128;d++)ref[h*128+d]/=sum;
        }
        Inputs a{upload(q),upload(k),upload(v),upload(mask),128,bytes*4,bytes,bytes*4,bytes,n,scale};
        auto y=upload(out);Split *buf;CK(cudaMalloc(&buf,28*(n/32)*sizeof(Split)));
        cudaEvent_t b,e1;CK(cudaEventCreate(&b));CK(cudaEventCreate(&e1));
        std::vector<int> modes{1,2,3,4,5,6,7,8,9,10,11,12};
        if(n==256)for(int mode=13;mode<=16;mode++)modes.push_back(mode);
        for(int rep=-1;rep<7;rep++){
            std::shuffle(modes.begin(),modes.end(),rand);
            for(auto mode:modes){
                CK(cudaEventRecord(b));
                for(int j=0;j<8;j++){
                    if(quant)group_launch<true>(mode,a,buf,y,0);
                    else group_launch<false>(mode,a,buf,y,0);
                }
                CK(cudaEventRecord(e1));CK(cudaEventSynchronize(e1));float ms;
                CK(cudaEventElapsedTime(&ms,b,e1));
                CK(cudaMemcpy(out.data(),y,out.size()*4,cudaMemcpyDeviceToHost));
                double mx=0,ss=0;
                for(int l=0;l<out.size();l++){
                    double d=std::abs(out[l]-ref[l]);
                    if(!std::isfinite(d)||d>2e-5){fprintf(stderr,"Mismatch %d %d %g\n",mode,l,d);return 3;}
                    mx=std::max(mx,d);ss+=d*d;
                }
                if(rep>=0)printf("%s,%d,%d,%d,%d,%.5f,%.8g,%.8g\n",quant?"q8_0":"f16",n,valid,mode,rep,ms*125,mx,sqrt(ss/out.size()));
            }
        }
        CK(cudaFree((void*)a.q));CK(cudaFree((void*)a.k));CK(cudaFree((void*)a.v));CK(cudaFree((void*)a.mask));CK(cudaFree(y));CK(cudaFree(buf));
        CK(cudaEventDestroy(b));CK(cudaEventDestroy(e1));fflush(stdout);
    }
}
