"""Generate exact single-slot optimizations for pinned b13525."""
from pathlib import Path
src=Path(__file__).parent
def sub(t,a,b):
    assert t.count(a)==1,a
    return t.replace(a,b)
def save(name,t):
    Path(name).write_text(t)
# The model-independent sampler path has no checkpoint, graph or weight hooks.
base=Path('llama/tools/server/server-context.cpp').read_text()
orig=Path('server23.cpp').read_text()
a=orig.index('    void init_sampler23() const')
b=orig.index('    bool need_embd() const',a)
marker='    bool need_embd() const'
base=sub(base,marker,orig[a:b]+marker)
base=sub(base,'    void pre_decode() {','    __attribute__((used,noinline)) void pre_decode() {')
base=sub(base,'                        slot.init_sampler();','                        slot.init_sampler23();')
save('common33.cpp',base)
# A single table drives both host offsets and the CUDA captures. Keep the
# original point at -4 and retain at least 36 queries on the MMQ path.
points=[16,32,40,48,52,56,60,64,68,72,80,88]
seq=','.join(map(str,points))
save('points33.h',sub((src/'points31.h').read_text(),'16,32,48,56,64,72,80,88',seq))
save('server33.cpp',sub(Path('server31.cpp').read_text(),'points31.h','points33.h'))
c=(src/'capture31.cuh').read_text().replace('points31.h','points33.h')
c=sub(c,'const int stop=k<3 ? 16*(k+1) : 32+8*k;',
       'constexpr int cuts[]={'+seq+'};\n    const int stop=cuts[k];')
save('capture33.cuh',c)
g=Path('gdn31.cu').read_text().replace('capture31.cuh','capture33.cuh')
i=g.index('            if((pos==16')
j=g.index('                float *out=snapshot',i)
lut=[points.index(k) if k in points else -1 for k in range(0,128,4)]
g=g[:i]+'''            const int index=pos%4 ? -1 : index33[pos/4];
            if(index>=0){
'''+g[j:]
g=sub(g,'struct Layout {','__constant__ int index33[32]={'+','.join(map(str,lut))+'};\nstruct Layout {')
# Q and K are shared across all 128 state columns. Normalize and scale once
# in the existing prologue. Keep both roundings and use FP32 storage.
g=sub(g,'float4 *f){','float4 *f,float *packed){')
g=sub(g,'    int i=h*a.b1+t*a.b2;', '''    if(packed && h<a.groups){
        const int row=(t*a.groups+h)*128;
        const int j=threadIdx.x;
        const float4 u=((const float4*)(a.q+q))[j];
        const float4 v=((const float4*)(a.k+q))[j];
        const float r=p.qk_scale;
        ((float4*)(packed+2*row))[j]=make_float4((sq*u.x)*r,(sq*u.y)*r,(sq*u.z)*r,(sq*u.w)*r);
        ((float4*)(packed+2*row+128))[j]=make_float4((sk*v.x)*r,(sk*v.y)*r,(sk*v.z)*r,(sk*v.w)*r);
    }
    int i=h*a.b1+t*a.b2;''')
g=sub(g,'template<bool Pro,bool Save=false>', 'template<bool Pro,bool Save=false,bool Packed=false>')
g=sub(g,'if constexpr(Pro){\n                k[r]', 'if constexpr(Pro && !Packed){\n                k[r]')
g=sub(g,'    if(p){\n        ggml_cuda_pool_alloc', '''    if(p){
        static const bool pack=!getenv("P33_NO_PACK");
        ggml_cuda_pool_alloc<float> kv(ctx.pool());
        if(pack)kv.alloc(size_t(a.groups)*n*256);
        ggml_cuda_pool_alloc''')
g=sub(g,'(a,*p,params.get());','''(a,*p,params.get(),pack?kv.get():nullptr);
        if(pack){
            ++counts.packed;
            a.q=kv.get();a.k=a.q+128;a.q1=256;a.q2=a.groups*256;
        }''')
g=sub(g,'    int split=0','    int packed=0;\n    int split=0')
g=sub(g,'~Counts(){','~Counts(){fprintf(stderr,"P33 prepared=%d\\n",packed);')
g=sub(g,'            step<true,true><<<','''            if(pack)step<true,true,true><<<grid,block,0,st>>>(a,params.get(),p->qk_scale,scale,snapshot);
            else step<true,true><<<''')
g=sub(g,'        }else step<true><<<','''        }else if(pack)step<true,false,true><<<grid,block,0,st>>>(a,params.get(),p->qk_scale,scale);
        else step<true><<<''')
save('gdn33.cu',g)
a=Path('attention31.cu').read_text()
a=sub(a,'(n>=36 && n<=76 && n%8==4)','(n>=36 && n<=84 && n%4==0)')
save('attention33.cu',a)
f=Path('fuse31.cu').read_text()
f=f.replace('t->ne[1]<=76 && t->ne[1]%8==4','t->ne[1]<=84 && t->ne[1]%4==0')
f=f.replace('n<=76 && n%8==4','n<=84 && n%4==0')
# Include full 128-row prompt tiles. Never touch the one-column graph.
f=f.replace('t->ne[1]==N ||','t->ne[1]==128 || t->ne[1]==N ||')
f=sub(f,'if(n!=124','if(n!=128 && n!=124')
f=sub(f,'int count=0,planned','int full=0;\n    int count=0,planned')
f=sub(f,'~State(){','~State(){fprintf(stderr,"P33 full=%d\\n",full);')
f=sub(f,'    silu_pack<<<','    if(n==128)++s.full;\n    silu_pack<<<')
save('fuse33.cu',f)
