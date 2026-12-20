#pragma once
// Each block stages 32 keys of a KV group once. Interleave the N causal
// queries of a head so one conversion supplies all N dot products.
template<int N,int H>
__global__ void dot17(View15 a,float* __restrict__ dots){
    constexpr int W=(7+H-1)/H;
    __shared__ half2 K[32][65];
    __shared__ float Q[7*N][128];
    int l=threadIdx.x,w=threadIdx.y,i=w*32+l;
    int g=blockIdx.y,b=blockIdx.x*32;
    for(int u=i;u<512;u+=W*32){
        int r=u/16,c=(u%16)*4;
        uint4 z=__ldg((const uint4*)(a.k+(b+r)*a.ks+g*a.kh+2*c));
        #pragma unroll
        for(int p=0;p<4;p++)K[r][c+p]=((half2*)&z)[p];
    }
    for(int u=w;u<7*N;u+=W){
        float4 v=__ldg((const float4*)(a.q+u%N*a.qs+(g*7+u/N)*a.qh+4*l));
        *(float4*)(&Q[u][4*l])=make_float4(v.x*a.scale,v.y*a.scale,v.z*a.scale,v.w*a.scale);
    }
    __syncthreads();
    float prod[H*N]={};
    #pragma unroll 8
    for(int j=0;j<64;j++){
        float2 k=__half22float2(K[l][j]);
        #pragma unroll
        for(int q=0;q<H*N;q++){
            int u=min(w*H*N+q,7*N-1);
            prod[q]=fmaf(k.x,Q[u][2*j],prod[q]);
            prod[q]=fmaf(k.y,Q[u][2*j+1],prod[q]);
        }
    }
    #pragma unroll
    for(int q=0;q<H*N;q++){
        int h=w*H+q/N,t=q%N;
        if(h<7)dots[((t*4+g)*7+h)*a.len+b+l]=prod[q]+__half2float(a.mask[t*a.ms+b+l]);
    }
}
// Keep the two 32-element reductions separate, in registers in a single warp.
// A max over 64 finite or masked values can be regrouped. Sums cannot.
__global__ void soft17(int len,float *dots,float *factors,float2 *meta){
    int h=blockIdx.y,p=blockIdx.x,l=threadIdx.x;
    float top=-FLT_MAX/2.f,s0=0,s1=0;
    for(int b=p;b<len/64;b+=8){
        int i=h*len+64*b+l;
        float x=dots[i],y=dots[i+32];
        float m=fmaxf(top,fmaxf(x,y)+FATTN_KQ_MAX_OFFSET);
        float next=warp_reduce_max<32>(m);
        float f=__expf(top-next),z0=__expf(x-next),z1=__expf(y-next);
        top=next;s0=fmaf(s0,f,z0);s1=fmaf(s1,f,z1);
        dots[i]=z0;dots[i+32]=z1;
        if(!l)factors[h*(len/64)+b]=f;
    }
    s0=warp_reduce_sum<32>(s0);s1=warp_reduce_sum<32>(s1);
    if(!l)meta[h*8+p]=make_float2(top,s0+s1);
}
// Adjacent queries share one V load. Keep the two parity chains and
// the b13525 multiply-before-rescale convention, including the first tile.
template<int N,int H,int D,bool Shuffle,bool Nearby=false>
__global__ void values17(View15 a,const float* __restrict__ dots,
        const float* __restrict__ factors,float* __restrict__ out){
    constexpr int sets=(7*N+H-1)/H;
    int x=threadIdx.x,w=threadIdx.y,g=Nearby?blockIdx.y/8:blockIdx.y/sets,p=Nearby?blockIdx.y%8:blockIdx.x;
    int start=(Nearby?blockIdx.x:blockIdx.y%sets)*H;
    int ids[H];
    #pragma unroll
    for(int j=0;j<H;j++){
        int q=min(start+j,N*7-1);
        ids[j]=((q%N)*4+g)*7+q/N;
    }
    float acc[H][D]={};
    for(int b=p;b<a.len/64;b+=8){
        float prob[H];
        if constexpr(Shuffle){
            #pragma unroll
            for(int j=0;j<H;j++)prob[j]=__ldg(dots+ids[j]*a.len+b*64+w+2*(x%32));
        }
        #pragma unroll 4
        for(int r=0;r<32;r++){
            int pos=b*64+2*r+w;
            const auto ptr=a.v+g*a.vh+pos*a.vs+x*D;
            float v[D];
            if constexpr(D==2){
                float2 f=__half22float2(__ldg((const half2*)ptr));v[0]=f.x;v[1]=f.y;
            }else{
                uint2 u=__ldg((const uint2*)ptr);
                float2 f=__half22float2(*(half2*)&u.x),s=__half22float2(*(half2*)&u.y);
                v[0]=f.x;v[1]=f.y;v[2]=s.x;v[3]=s.y;
            }
            #pragma unroll
            for(int j=0;j<H;j++){
                float z;
                if constexpr(Shuffle)z=__shfl_sync(0xffffffff,prob[j],r);
                else z=__ldg(dots+ids[j]*a.len+pos);
                float f=(r==0)?__ldg(factors+ids[j]*(a.len/64)+b):1.f;
                #pragma unroll
                for(int i=0;i<D;i++)
                    acc[j][i]=r==0?fmaf(acc[j][i],f,__fmul_rn(v[i],z)):fmaf(v[i],z,acc[j][i]);
            }
        }
    }
    __shared__ float odd[H][128];
    if(w)for(int j=0;j<H;j++)for(int i=0;i<D;i++)odd[j][x*D+i]=acc[j][i];
    __syncthreads();
    if(!w)for(int j=0;j<H;j++)if(start+j<7*N)for(int i=0;i<D;i++)
        out[(ids[j]*8+p)*128+x*D+i]=acc[j][i]+odd[j][x*D+i];
}
template<int N> static void joint17(View15 a,float *d,float *f,float *out,float2 *meta,int mode,cudaStream_t st){
    if(mode==12)dot15<4><<<dim3(a.len/32,4,N),dim3(32,4),0,st>>>(a,d);
    else if(mode==8 || mode==13)dot17<N,2><<<dim3(a.len/32,4),dim3(32,4),0,st>>>(a,d);
    else dot17<N,1><<<dim3(a.len/32,4),dim3(32,7),0,st>>>(a,d);
    STAMP17(1);
    soft17<<<dim3(8,28*N),32,0,st>>>(a.len,d,f,meta);
    STAMP17(2);
#define V17(H,D,SH) values17<N,H,D,SH><<<dim3(8,4*((7*N+H-1)/H)),dim3(128/D,2),0,st>>>(a,d,f,out)
    switch(mode){
        case 7:case 8:values15<2,4><<<dim3(8,8,N),dim3(64,2),0,st>>>(a,d,f,out);break;
        case 9:V17(4,2,false);break;
        case 10:V17(4,2,true);break;
        case 11:V17(4,4,true);break;
        case 12:case 13:case 14:V17(7,2,true);break;
        case 15:V17(3,2,true);break;
        case 16:V17(7,2,false);break;
        case 17:V17(2,2,true);break;
        case 18:V17(3,4,true);break;
        case 19:V17(5,2,true);break;
        case 20:values17<N,3,2,true,true><<<dim3((7*N+2)/3,32),dim3(64,2),0,st>>>(a,d,f,out);break;
        case 21:values17<N,2,2,true,true><<<dim3((7*N+1)/2,32),dim3(64,2),0,st>>>(a,d,f,out);break;
        case 22:values17<N,4,2,true,true><<<dim3((7*N+3)/4,32),dim3(64,2),0,st>>>(a,d,f,out);break;
        case 23:values17<N,4,4,true,true><<<dim3((7*N+3)/4,32),dim3(32,2),0,st>>>(a,d,f,out);break;
        default:abort();
    }
#undef V17
}
