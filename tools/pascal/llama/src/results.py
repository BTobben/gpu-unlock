"""Recalculate the comparisons from JSON, kernels, logs and quality checks. No CUDA required."""
from pathlib import Path
import collections,csv,json,re,statistics as st,sys
src=Path(__file__).resolve().parent
o=Path(sys.argv[1]) if len(sys.argv)>1 else src.parent
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(name,data):
    if not data:return
    with (o/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
results=[];times=[];info=[]
modes=['stock','phase4','phase5']
for k,manifest in json.loads((src/'models.json').read_text()).items():
    d=o/k
    if not (d/'phase5-quality.csv').exists():continue
    for m in modes:
        assert (d/(m+'-quality.csv')).read_bytes()==(d/'stock-quality.csv').read_bytes(),(k,m)
    assert len(read(d/'stock-quality.csv'))==48
    log=(d/'dispatch.txt').read_text()
    placements=re.findall(r'offloaded (\d+/\d+) layers',log)
    assert len(placements)>=3 and len(set(placements))==1,(k,placements)
    buf=re.findall(r'CUDA0 model buffer size =\s+([0-9.]+) MiB',log)
    assert buf and len(set(buf))==1
    packed=re.findall(r'P5 pack tensors=(\d+) ms=([\d.]+)',log)
    assert packed
    sel=read(d/'selection.csv');chosen=[x for x in sel if x['selected']=='1' and int(x['mode'])]
    assert all(int(x['bit_equal']) and int(x['wins'])>=5 and float(x['packed_us'])<.985*float(x['base_us']) for x in chosen)
    assert len((d/'phase5.txt').read_text().splitlines())==len(chosen)
    hits={}
    for m,n in [('phase4',4),('phase5',5)]:
        calls,count=map(int,re.search(r'P%d calls=(\d+) hits=(\d+)'%n,log).groups())
        hits[m]=count/48
    sensors=read(d/'sensors.csv')
    item=dict(model=k,GGUF_GB=round(sum(x['size'] for x in manifest)/1e9,4),gpu_layers=placements[0],model_MiB=buf[0],optimized_shapes=len(chosen),tune_checks=len(read(d/'tune.csv')),matched_logits=48,phase4_calls_token=hits['phase4'],phase5_calls_token=hits['phase5'],median_pack_ms=round(st.median(float(x[1]) for x in packed),2),peak_degC=max(int(x['temp_C']) for x in sensors),min_free_MiB=min(int(x['free_MiB']) for x in sensors))
    for m in modes:
        f=d/f'perf-{m}.txt';item['text_'+m]=''
        if f.exists():
            assert (d/f'text-{m}.txt').read_bytes()==(d/'text-stock.txt').read_bytes()
            item['text_'+m]=re.search(r'63 runs.*?([\d.]+) tokens per second',f.read_text()).group(1)
    info.append(item)
    for test in ('tg64','tg128','d2048','d4096','kv4096'):
        groups={m:sorted(d.glob(f'{test}-*-{m}.json')) for m in modes}
        if not groups['stock'] or len(set(map(len,groups.values())))!=1:continue
        samples={m:[] for m in modes}
        settings=set()
        for m,paths in groups.items():
            for p in paths:
                q,=json.loads(p.read_text())
                assert q['n_threads']==8 and q['n_batch']==q['n_ubatch']==128 and q['n_prompt']==0
                assert q['gpu_info']=='NVIDIA GeForce GTX 1070' and q['build_number']==13525 and q['build_commit']=='a902b6a89' and q['backends']=='CUDA'
                assert Path(q['model_filename']).name==manifest[0]['name']
                assert q['n_depth']=={'d2048':2048,'d4096':4096,'kv4096':4096}.get(test,0)
                assert q['type_k']==q['type_v']==('q8_0' if test=='kv4096' else 'f16')
                assert q['n_gen']==(128 if test=='tg128' else 64)
                settings.add(tuple(q[x] for x in ['n_gpu_layers','model_size','model_n_params','flash_attn','n_depth','n_gen','type_v','type_k','n_batch','n_ubatch','n_threads']))
                ss=[x for x in sensors if x['run']==p.stem]
                assert ss
                for ti,ns in enumerate(q['samples_ns']):
                    r=1e9*q['n_gen']/ns
                    assert abs(r-q['samples_ts'][ti])<.001
                    samples[m].append(r)
                    times.append(dict(model=k,test=test,version=m,run=p.stem,rep=ti+1,tps=round(r,6),time_ns=ns,stamp=q['test_time'],gpu_layers=q['n_gpu_layers'],max_temp_C=max(int(x['temp_C']) for x in ss),min_free_MiB=min(int(x['free_MiB']) for x in ss)))
        assert len(settings)==1 and len(set(map(len,samples.values())))==1
        a,b,c=[st.mean(samples[m]) for m in modes]
        target={'7B-Q4':40,'7B-Q5':35}.get(k)
        record=dict(model=k,test=test,depth=q['n_depth'],tokens=q['n_gen'],kv=q['type_k'],layers=placements[0],processes=len(groups['stock']),samples=len(samples['stock']),stock=round(a,5),phase4=round(b,5),phase5=round(c,5),gain_stock_pct=round(100*(c/a-1),3),gain_phase4_pct=round(100*(c/b-1),3),p5_min=round(min(samples['phase5']),4),p5_max=round(max(samples['phase5']),4),p5_sd=round(st.stdev(samples['phase5']),4) if len(samples['phase5'])>1 else '',target=target or '',at_target=sum(x>=target for x in samples['phase5']) if target else '')
        results.append(record)
        print(k,test,record['samples'],*[round(n,2) for n in (a,b,c)],record['gain_stock_pct'],record['gain_phase4_pct'])
write('results.csv',results);write('samples.csv',times);write('models.csv',info)
