// Compare compact grids to dense phase 11 with excluded keys set to minus infinity.
// Each value and mask is deterministic. Causal rows end at different keys.
#include "tiled.cuh"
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
template<bool quant> void run(int depth){
    const int len=depth+256,stride=quant?136:256,nt=len/128;
    auto q=alloc<float>(4*3584),out=alloc<float>(4*3584);
    auto k=alloc<unsigned char>(4*stride*len),v=alloc<unsigned char>(4*stride*len);
    auto mask=alloc<half>(4*len);auto dense=alloc<half>(4*len);
    auto buf=alloc<Split>(28*nt*4);
    init<<<len*2,256>>>(q,mask,k,v,len,stride,quant,depth);
    Inputs a{q,k,v,mask,128,4*stride,stride,4*stride,stride,len,.08838835f};
    std::vector<half> mapped(4*len);
    std::vector<int> ids(depth);
    for(int i=0;i<depth;i++)ids[i]=(i*37)%1999;
    Rank12 ranks=rank12(ids.data(),depth);
    ok(cudaMemcpyToSymbol(deviceRanks12,&ranks,sizeof(ranks)));
    for(int mode=1;mode<=3;mode++)for(int nq=1;nq<=4;nq++){
        std::vector<float> x(nq*3584),y(nq*3584);
        int ncases=0;double worst=0;
        for(int layer=0;layer<28;layer++){
            Plan12 p=plan12(nt,layer,mode);if(p.count==nt)continue;
            bool use[130]={};
            for(int j=0;j<p.count;j++){
                int t=mode==3&&j>=4&&j<16?ranks.tile[nt][j-4]:p.source(j);
                if(t<0||t>=nt||use[t]||(j>0&&(mode==3&&j>4&&j<=16?ranks.tile[nt][j-5]:p.source(j-1))>=t))exit(4);
                use[t]=true;
            }
            for(int t=0;t<nt;t++){
                bool expected=t<p.front||t>=nt-p.back||(mode==3?std::find(ranks.tile[nt],ranks.tile[nt]+12,t)!=ranks.tile[nt]+12:(t-p.front)%p.step==p.phase);
                if(use[t]!=expected)exit(5);
            }
            for(int i=0;i<nq;i++)for(int t=0;t<len;t++)
                mapped[i*len+t]=__float2half(use[t/128]&&t<=depth+i?0.f:-INFINITY);
            ok(cudaMemcpy(dense,mapped.data(),nq*len*2,cudaMemcpyHostToDevice));
            auto b=a;b.mask=dense;
            group2x<quant,128,16><<<dim3(nt*nq,4),128>>>(b,buf,nq,3584,len);
            merge7<8><<<28*nq,dim3(32,8)>>>(buf,out,nt);
            ok(cudaMemcpy(x.data(),out,x.size()*4,cudaMemcpyDeviceToHost));
            ok(cudaMemset(out,0xff,x.size()*4));
            tiled11<quant,4,2,false,false,true><<<dim3(p.count*nq,4),128>>>(a,buf,nq,3584,len,p);
            merge7<8><<<28*nq,dim3(32,8)>>>(buf,out,p.count);
            ok(cudaMemcpy(y.data(),out,y.size()*4,cudaMemcpyDeviceToHost));
            for(size_t i=0;i<x.size();i++){
                if(!std::isfinite(x[i])||!std::isfinite(y[i]))exit(6);
                worst=std::max(worst,std::abs(double(x[i])-y[i]));
            }
            ncases++;
        }
        printf("%s %d %d %d %d %zu %.9g\n",quant?"q8_0":"f16",depth,mode,nq,ncases,ncases*x.size(),worst);
        fflush(stdout);
        if(worst>1.e-5)exit(7);
    }
    ok(cudaFree(q));ok(cudaFree(k));ok(cudaFree(v));ok(cudaFree(mask));ok(cudaFree(dense));ok(cudaFree(buf));ok(cudaFree(out));
}
int main(){
    puts("KV depth mode queries cases floats max_abs_error");
    for(int d:{8192,16384}){run<false>(d);run<true>(d);}
}
