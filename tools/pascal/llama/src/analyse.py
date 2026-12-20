"""Recompute the paired table from llama-bench JSON, preserving run order."""
import json,re,csv,math,statistics as st,sys
from pathlib import Path
src=Path(__file__).resolve().parent
root=Path(sys.argv[1]) if len(sys.argv)>1 else src.parent
allmodels=json.loads((src/'models.json').read_text())
table=[]
for name,items in allmodels.items():
    d=root/name
    if not (d/'4-pascal.json').is_file() or not (d/'4-pascal.json').read_text().strip().endswith(']'):continue
    def read(key):
        a,b=json.loads((d/f'{key}.json').read_text())
        for r in (a,b):
            assert r['build_commit']=='a902b6a89' and r['backends']=='CUDA' and r['gpu_info'].endswith('GTX 1070')
            assert r['n_depth']==0 and r['type_k']==r['type_v']=='f16' and r['flash_attn']==-1
            assert Path(r['model_filename']).name==items[0]['name']
            assert r['n_threads']==8 and r['n_batch']==r['n_ubatch']==128 and len(r['samples_ts'])==(1 if name.startswith('7B') else 2)
        assert (a['n_prompt'],a['n_gen'],b['n_prompt'],b['n_gen'])==(128,0,0,64)
        return a,b
    control=read('control')
    runs={m:[read(f'{i}-{m}') for i in range(1,5)] for m in ['stock','pascal']}
    assert len({r['n_gpu_layers'] for seq in runs.values() for case in seq for r in case})==1
    assert (d/'quality-stock.csv').read_bytes()==(d/'quality-pascal.csv').read_bytes()
    quality=list(csv.DictReader((d/'quality-stock.csv').open()))
    assert len(quality)==48
    log=(d/'dispatch.txt').read_text()
    layers=re.findall(r'offloaded (\d+/\d+) layers',log)
    assert len(layers)>=2 and len(set(layers))==1
    offloaded,total=map(int,layers[0].split('/'))
    assert offloaded==min(total,control[0]['n_gpu_layers'])==min(total,runs['stock'][0][0]['n_gpu_layers'])
    if (d/'placement.json').exists():
        assert json.loads((d/'placement.json').read_text())['selected_layers']==offloaded
    if (d/'selection.csv').exists():
        selected=[]
        for r in csv.DictReader((d/'selection.csv').open()):
            mode=int(r['choice'])
            if not mode:continue
            assert r['bit_equal_'+str(mode)]=='True'
            assert float(r[['','one_us','two_us'][mode]])<.98*float(r['stock_us'])
            selected.append(tuple(int(r[c]) for c in ('type','k','rows','choice')))
        assert selected==[tuple(map(int,line.split())) for line in (d/'plan.txt').read_text().splitlines()]
    dispatch=[(int(re.search(r'calls=(\d+)',l)[1]), *[int(z) for z in re.findall(r'q\d+=(\d+)',l)]) for l in log.splitlines() if l.startswith('K_PLAN calls=')]
    assert len(dispatch)>=6 and all(sum(v[1:])>0 for v in dispatch[-4:])
    # A reset of elapsed time marks a retry. Only the last attempt produced the retained JSON.
    series={}
    for r in csv.DictReader((d/'sensors.csv').open()):
        tag=r['run']
        if not tag[0].isdigit():continue
        if tag not in series or float(r['sec'])<float(series[tag][-1]['sec']):series[tag]=[]
        series[tag].append(r)
    assert len(series)==8
    obs=[r for rows in series.values() for r in rows]
    result={'model':name,'offload':layers[0],'max_temp_C':max(int(r['temp_C']) for r in obs),
            'min_free_MiB':min(int(r['free_MiB']) for r in obs),
            'custom_pct':round(100*sum(dispatch[-1][1:])/dispatch[-1][0],1),
            'quality_tokens':len(quality)}
    for j,key in enumerate(['pp128','tg64']):
        a,b=[[r[j]['avg_ts'] for r in runs[m]] for m in runs]
        delta=[100*(p/s-1) for p,s in zip(b,a)]
        metrics={'stock':st.mean(a),'pascal':st.mean(b),'delta_pct':100*(st.mean(b)/st.mean(a)-1),
                 'wins':sum(x>0 for x in delta),'min_pct':min(delta),'max_pct':max(delta),
                 'control':control[j]['avg_ts']}
        result.update({key+'_'+k:round(v,3) for k,v in metrics.items()})
    table.append(result)
    print(result)
if table:
    table.sort(key=lambda r:(float(r['model'].split('B')[0]),r['model'])) 
    with (root/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=table[0]);writer.writeheader();writer.writerows(table)
