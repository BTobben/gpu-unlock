"""Pick stable CUDA settings by median of seven shuffled trials per shape."""
import csv,statistics,sys
from pathlib import Path
from collections import defaultdict
samples=defaultdict(lambda:defaultdict(list))
for r in csv.DictReader(Path(sys.argv[1]).open()):
    k=int(r['blocks']);opt=tuple(int(r[x]) for x in ('groups','unroll','stream'))
    assert r['type']==('Q6_K' if k<32 else 'Q4_0')
    samples[k][opt].append(float(r['us']))
assert sorted(samples)==[10,16,80,128,288,384]
out=['#pragma once','// Fixed sm_61 launches. See select22.py and the accompanying timing records.','template<int K> struct Launch22 { static constexpr int g=K>=192?1:2,u=2; static constexpr bool stream=true; };']
for k in sorted(samples):
    assert len(samples[k])==(7 if k<32 else 10)
    assert all(len(seq)==7 and min(seq)>0 for seq in samples[k].values())
    ref=(1 if k>=192 else 2,2,int(k>=32))
    med={opt:statistics.median(v) for opt,v in samples[k].items()}
    top=min(med,key=med.get)
    # Discard marginal or inconsistent changes from the baseline.
    if med[top]>.99*med[ref] or sum(a<b for a,b in zip(samples[k][top],samples[k][ref]))<5:top=ref
    g,u,s=top
    print(k,'reference',ref,med[ref],'selected',top,med[top])
    out.append(f'template<> struct Launch22<{k}> {{ static constexpr int g={g},u={u}; static constexpr bool stream={s}; }};')
out.append("""template<int K>
static void launch_mat22(const unsigned char *w,const block_q8_1 *x,int pitch,float *out,int rows,cudaStream_t st){
    using T=Launch22<K>;
    if(rows%(4*T::g))abort();
    mat14<K,1,T::g,T::u,T::stream><<<rows/(4*T::g),dim3(32,2*T::g),0,st>>>(w,x,pitch,out,rows);
}
template<int K>
static void launch_head22(const void *w,const block_q8_1 *x,int pitch,float *out,int rows,cudaStream_t st){
    using T=Launch22<K>;
    if(rows%T::g)abort();
    head20<1,T::g,T::u,true,true,K><<<rows/T::g,dim3(32,2*T::g),0,st>>>((const block_q6_K*)w,x,pitch,out);
}""")
Path(sys.argv[2]).write_text('\n'.join(out)+'\n')
