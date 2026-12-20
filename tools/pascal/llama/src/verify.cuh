void launch9(int,int,int,int,const void*,const void*,int,float*,void*,cudaStream_t);
struct Verify9 {
    int mode[3][4]={};bool tested[3][4]={};long hits[3]={};
    Verify9(){
        if(const char *p=getenv("PASCAL_PROFILE")){
            FILE *f=fopen(p,"r");if(!f)abort();
            for(auto &r:mode)for(int j=0;j<4;j++)if(fscanf(f,"%d",&r[j])!=1||r[j]<0||r[j]>(j==3?4:8))abort();
            fclose(f);
        }
    }
    ~Verify9(){fprintf(stderr,"P9 multi2=%ld multi3=%ld multi4=%ld\n",hits[0],hits[1],hits[2]);}
} static v9;
static void verify9(ggml_backend_cuda_context &ctx,int n,int k,int rows,const void*w,
                    const void*x,int pitch,float*y,cudaStream_t stream){
    const int j=rows==18944?0:k==18944?1:rows==3584?2:3;
    int m=v9.mode[n-2][j];v9.hits[n-2]++;
    const char*path=getenv("PASCAL_EVENTS");
    bool test=path&&!v9.tested[n-2][j];
    ggml_cuda_pool_alloc<char> scratch(ctx.pool());
    if((test||m>=3)&&j!=3)scratch.alloc(n*(k/32)*40);
    auto call=[&](int a){launch9(a,k,rows,n,w,x,pitch,y,scratch.get(),stream);};
    if(test){
        v9.tested[n-2][j]=true;
        FILE*f=fopen(path,"a");if(!f)abort();
        std::vector<float> base(rows*n),out(rows*n);size_t bytes=rows*n*4;
        call(0);CUDA_CHECK(cudaMemcpyAsync(base.data(),y,bytes,cudaMemcpyDeviceToHost,stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaEvent_t a,b;CUDA_CHECK(cudaEventCreate(&a));CUDA_CHECK(cudaEventCreate(&b));
        std::vector<int> modes{0,1,2,3,4,5,6,7,8};if(j==3)modes.resize(5);
        std::mt19937 rng(919+n*31+j);
        for(int trial=-1;trial<9;trial++){
            std::shuffle(modes.begin(),modes.end(),rng);
            for(int op:modes){
                int rep=j==3?1:j==2?10:4;
                CUDA_CHECK(cudaEventRecord(a,stream));
                for(int r=0;r<rep;r++)call(op);
                CUDA_CHECK(cudaEventRecord(b,stream));
                CUDA_CHECK(cudaMemcpyAsync(out.data(),y,bytes,cudaMemcpyDeviceToHost,stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));float ms;
                CUDA_CHECK(cudaEventElapsedTime(&ms,a,b));
                if(trial>=0)fprintf(f,"%d,%d,%d,%d,%d,%d,%.5f,%d\n",n,j,k,rows,op,trial,ms*1000/rep,!memcmp(out.data(),base.data(),bytes));
            }
        }
        CUDA_CHECK(cudaEventDestroy(a));CUDA_CHECK(cudaEventDestroy(b));fclose(f);
    }
    call(m);
}
