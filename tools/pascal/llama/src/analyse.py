from pathlib import Path
import math, csv, json, statistics as st
import sys
base = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
def inspect(folder, modes, indices):
    for idx in indices:
        perf = {}
        for mode in modes:
            runs = [json.loads(p.read_text())[idx] for p in sorted(folder.glob(f'[1-6]-{mode}.json'))]
            if len(runs)!=6: continue
            assert all(d['build_number']==13525 and d['backends']=='CUDA' and d['gpu_info'].endswith('GTX 1070') for d in runs)
            samples = [v for d in runs for v in d['samples_ts']]
            perf[mode]=[d['avg_ts'] for d in runs]
            print(folder.name,mode,'pp',runs[0]['n_prompt'],'tg',runs[0]['n_gen'],'n',len(samples),
                  'median %.3f mean %.3f sd %.3f' % (st.median(samples),st.mean(samples),st.stdev(samples)))
        if 'stock' in perf and 'pascal' in perf:
            gains=[(y/x-1)*100 for x,y in zip(perf['stock'],perf['pascal'])]
            print('change by pair', [round(r,2) for r in gains], 'mean of changes %.3f'%st.mean(gains),
                  'ratio of means %.3f'%((st.mean(perf['pascal'])/st.mean(perf['stock'])-1)*100))
for name in ['runs','v2']:
    folder=base/name
    if not folder.is_dir(): continue
    inspect(folder,['stock','control','pascal'],[0,1])
    q=(folder/'quality-stock.csv').read_bytes()
    assert q==(folder/'quality-pascal.csv').read_bytes()==(folder/'quality-control.csv').read_bytes()
    test=list(csv.DictReader((folder/'quality-stock.csv').open()))
    print('quality', len(test), 'PPL',math.exp(st.mean(float(r['nll']) for r in test)))
    data=list(csv.DictReader((folder/'micro.csv').open()))
    print('worst relative L2',max(float(r['rel_l2_vs_cpu']) for r in data))
    for op in dict.fromkeys(r['name'] for r in data):
        rates={}
        for mode in ['raw','stock','pascal']:
            obs=[r for r in data if r['name']==op and r['backend']==mode]
            if not obs: continue
            assert len(obs)==12 and all(float(r['max_abs_diff'])==0 for r in obs)
            rates[mode]=[round(st.median(float(r[f]) for r in obs),3) for f in ('us','weight_GBs')]
        print(op,rates, 'speedup %+.2f%%'%((rates['stock'][0]/rates['pascal'][0]-1)*100))
inspect(base/'tg128',['stock','pascal'],[0])
if (base/'tg128/telemetry.csv').exists():
    data=list(csv.DictReader((base/'tg128/telemetry.csv').open()))
    for key in ['pstate','mem_MHz','temp_C','power_W']:
        vals=[r[key] if key=='pstate' else float(r[key]) for r in data]
        print(key,min(vals),max(vals))
