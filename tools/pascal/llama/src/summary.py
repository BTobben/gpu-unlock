"""Recompute the paired comparisons and check placement, dispatch and output."""
import csv,json,sys,statistics as st,subprocess,re,itertools
from pathlib import Path
src=Path(__file__).resolve().parent
root=Path(sys.argv[1]) if len(sys.argv)>1 else src.parent
keys=sys.argv[2:] or ['7B-Q4','7B-Q5']
manifest=json.loads((src/'models.json').read_text())
def rows(f):
    with f.open() as stream:return list(csv.DictReader(stream))
def save(f,data):
    with f.open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
results=[]
for k in keys:
    d=root/k
    assert (d/'text-stock.txt').read_bytes()==(d/'text-phase4.txt').read_bytes()
    assert len((d/'text-phase4.txt').read_bytes())>60
    assert len(rows(d/'reference.csv'))==48
    for v in ['stock','phase3','phase4','validate','actual3']:
        assert (d/'reference.csv').read_bytes()==(d/(v+'-quality.csv')).read_bytes()
    assert json.loads((d/'placement.json').read_text())['selected_layers']==29
    log=(d/'dispatch.txt').read_text()
    offload=re.findall(r'offloaded (\d+/\d+) layers',log)
    assert len(offload)>=6 and set(offload)=={'29/29'}
    subprocess.run([sys.executable,src/'traces.py',d],stdout=subprocess.DEVNULL,check=True)
    trace=rows(d/'profile.csv')
    weights=sum(float(r['weight_MB']) for r in trace if r['version']=='stock')/1000
    assert len(trace)==21
    for v in ['phase3','phase4']:
        choices={tuple(x.split()[:3]):int(x.split()[3]) for x in (d/(v+'.txt')).read_text().splitlines()}
        for r in trace:
            if r['version']==v:
                assert int(r['mode'])==choices.get(tuple(r[t] for t in ['type','k','rows']),0)
    plan=[tuple(int(z) for z in l.split()) for l in (d/'phase4.txt').read_text().splitlines()]
    assert plan==[tuple(int(r[t]) for t in ['type','k','rows','mode']) for r in rows(d/'selection.csv') if r['chosen']=='1']
    paired=[]
    tags=[]
    for n,order in [(64,list(itertools.permutations(('stock','phase3','phase4')))),(128,[('stock','phase4'),('phase4','stock'),('phase4','stock'),('stock','phase4')])]:
        for i,seq in enumerate(order,1):
            for m in seq:
                tag=f'tg{n}-{i}-{m}'
                tags.append(tag)
                data=json.loads((d/(tag+'.json')).read_text())
                assert len(data)==(2 if n==64 else 1)
                for r in data:
                    assert r['build_commit']=='a902b6a89' and r['build_number']==13525 and r['gpu_info'].endswith('GTX 1070')
                    assert r['backends']=='CUDA' and r['n_threads']==8 and r['n_batch']==r['n_ubatch']==128 and r['n_gpu_layers']==99
                    assert r['n_depth']==0 and r['type_k']==r['type_v']=='f16' and not r['no_kv_offload'] and r['flash_attn']==-1
                    assert Path(r['model_filename']).name==manifest[k][0]['name'] and len(r['samples_ts'])==1
                    assert (r['n_prompt'],r['n_gen']) in [(128,0),(0,n)]
                    test='TG'+str(n) if r['n_gen'] else 'PP128'
                    paired.append(dict(model=k,test=test,round=i,order=' '.join(seq),version=m,ts=r['avg_ts'],utc=r['test_time']))
    assert tags==re.findall(r'^tg(?:64|128)-\d+-(?:stock|phase3|phase4)$',log,re.M)
    for tag in tags:
        chunk=log.split('\n'+tag+'\n',1)[1].split('\n',2)
        if 'phase4' in tag: assert re.match(r'P4 calls=\d+ hits=[1-9]',chunk[1])
        if 'phase3' in tag: assert 'K_PLAN calls' in chunk[1] and re.search(r'q[456]=[1-9]',chunk[1])
    save(d/'paired.csv',paired)
    out=[]
    for test in ('PP128','TG64','TG128'):
        for m,base in [('phase3','stock'),('phase4','stock'),('phase4','phase3')]:
            if test=='TG128' and 'phase3' in (m,base):continue
            a,b=[[r['ts'] for r in paired if r['version']==v and r['test']==test] for v in [base,m]]
            assert len(a)==len(b)==(4 if test=='TG128' else 6)
            gains=[100*(y/x-1) for x,y in zip(a,b)]
            row=dict(model=k,test=test,baseline=base,version=m,rounds=len(a),baseline_ts=st.mean(a),candidate_ts=st.mean(b),
                delta_pct=100*(st.mean(b)/st.mean(a)-1),wins=sum(g>0 for g in gains),min_pct=min(gains),max_pct=max(gains),
                baseline_sd=st.stdev(a),candidate_sd=st.stdev(b),weight_GBs_base=weights*st.mean(a) if test!='PP128' else '',
                weight_GBs_test=weights*st.mean(b) if test!='PP128' else '')
            row={q:round(t,4) if type(t)==float else t for q,t in row.items()}
            out.append(row)
            print(k,test,base,m,'%.2f -> %.2f (%+.2f%%), %d/%d'%(st.mean(a),st.mean(b),row['delta_pct'],row['wins'],len(a)))
    save(d/'summary.csv',out)
    results+=out
if len(keys)==2:save(root/'results.csv',results)
