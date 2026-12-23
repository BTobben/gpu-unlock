"""Preserve b13525 reduction order. Repack only eligible read-only matrices."""
from pathlib import Path
import make32
def sub(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
h=Path('head32.cuh').read_text()
h=sub(h,'template<int Rows>','template<int Rows,int Blocks>')
h=sub(h,'store32(const unsigned short *src,unsigned short *dst)','store32(const unsigned short *src,unsigned short *dst,int rows)')
h=sub(h,'count=Rows*10','count=Rows*Blocks')
h=sub(h,'i>=248320*10*105','i>=rows*Blocks*105')
Path('head34.cuh').write_text(h)
s=Path('q4phase32.cu').read_text()
s=sub(s,'"head32.cuh"','"head34.cuh"')
s=sub(s,'"launch32-head.cuh"','"launch34-head.cuh"')
s=sub(s,'F(80) F(128) F(288)','F(48) F(64) F(96) F(128) F(192) F(256) F(288) F(344) F(384)')
s=sub(s,'(!strcmp(getenv("MODE20"),"new")?320:512)','512')
s=sub(s,'!strcmp(getenv("MODEL20"),"q4") && ggml_cuda_info()', 'ctx.device==0 && ggml_cuda_info()')
s=sub(s,'pack_head29(w->data,p,rows,st);','pack34(w->data,p,rows,w->ne[0],st);')
s=sub(s,'launch_head29(packed,a,pitch,out,rows,st);','head34(packed,a,pitch,out,rows,k,st);')
s=sub(s,'const bool four=x->ne[1]==4 && w->type==GGML_TYPE_Q4_0;', 'const bool four=x->ne[1]==4 && w->type==GGML_TYPE_Q4_0 && !strcmp(getenv("MODEL20"),"q2");')
s=s[:s.index('    const bool q=!strcmp')]+r'''    const char *m=getenv("MODEL20");
    if(!m || r%8)return false;
    auto model=[&](const char *name){return strcmp(m,name)==0;};
    if(w->type==GGML_TYPE_Q6_K && r%32==0 &&
       (!strcmp(w->name,"token_embd.weight")||!strcmp(w->name,"output.weight"))){
        return (k==2048 && (r==128000 || r==128256 || r==65536 || r==248320)) ||
               (k==2560 && r==248320) || (k==3072 && r==131072) || (k==4096 && r==248320);
    }
    if(model("gemma") && !strcmp(w->name,"token_embd.weight"))
        return w->type==GGML_TYPE_Q8_0 && k==1536 && r==262144;
    if(w->type!=GGML_TYPE_Q4_0 || strncmp(w->name,"blk.",4))return false;
    if(model("q2")||model("llama1")||model("smol3"))
        return k==2048 || ((k==6144 || k==8192 || k==11008) && r==2048);
    if(model("ministral"))return k==3072 || ((k==4096 || k==9216) && r==3072);
    return model("gemma") && (k==1536 || ((k==2048 || k==4096 || k==6144 || k==12288) && r==1536));
}
'''+s[s.index('void ggml_cuda_mul_mat_vec_q('):]
Path('matrix34.cu').write_text(s)
t=Path('launch32-head.cuh').read_text()
t=t[:t.index('static void pack_head29')]+r'''
static void pack34(const void *src,void *dst,int rows,int width,cudaStream_t st){
    switch(width){
#define PACK34(B) case 256*B: store32<32,B><<<(rows*B*105+255)/256,256,0,st>>>((const unsigned short*)src,(unsigned short*)dst,rows); break;
        PACK34(8) PACK34(10) PACK34(12) PACK34(16)
#undef PACK34
        default:abort();
    }
}
static void head34(const void *w,const block_q8_1 *x,int pitch,float *out,int rows,int width,cudaStream_t st){
    switch(width){
#define HEAD34(B) case 256*B: head32<32,true,1,2,3,true,true,B><<<rows/2,dim3(32,2),0,st>>>((const block_q6_K*)w,x,pitch,out); break;
        HEAD34(8) HEAD34(10) HEAD34(12) HEAD34(16)
#undef HEAD34
        default:abort();
    }
}
'''
Path('launch34-head.cuh').write_text(t)
