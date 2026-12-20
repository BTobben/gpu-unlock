"""Audit the measured allocation, selected ranges, numerics and prefix cost."""
from pathlib import Path
import os,json,re,csv,math
o=Path(os.environ['O'])
z=json.loads((o/'summary.json').read_text())
log=(o/'checks/runtime.txt').read_text().splitlines()
checks={}
for tag in sorted(z['by_run']):
    # Only use a complete block belonging to this benchmark process.
    lines=log[log.index(tag)+1:]
    lines=lines[:next((i for i,line in enumerate(lines) if re.fullmatch(r'[a-z0-9-]+',line)),len(lines))]
    timings=[]
    for line in lines:
        if 'prompt eval time =' in line:
            ms=float(line.split('=')[1].split()[0])
        if line.startswith('FILL10 '):
            _,name,n,k=line.split()
            assert name==tag and int(n)==(len(timings)+1)*1024 and ms>0
            timings.append((int(k),ms))
            ms=None
    assert len(timings)==16
    row=checks[tag]={}
    for depth in (8192,16384):
        part=timings[:depth//1024]
        row[depth]=dict(fill_s=sum(x[1] for x in part)/1000,fill_tokens=sum(x[0] for x in part))
    if tag.startswith('stock'):continue
    layers={}
    for l,t,v,n in re.findall(r'P12 allocate layer=(\d+) K=(\S+) V=(\S+) bytes=(\d+)','\n'.join(lines)):
        i=int(l)
        assert i not in layers and 0<=i<28
        assert t==v==('q8_0' if 4<=i<24 and i%4!=0 else 'f16')
        assert int(n)==16640*2*(544 if t=='q8_0' else 1024)
        layers[i]=(t,int(n))
    assert len(layers)==28
    row['kv_MiB']=sum(n for _,n in layers.values())/2**20
    captures=re.findall(r'P12 depth=(\d+) layer=(\d+) kv=(\S+) tiles=(\d+)/(\d+)','\n'.join(lines))
    assert len(captures)==56
    for d in (8192,16384):
        selected={}
        for padded,l,t,a,b in captures:
            if (int(padded)>12288)!=(d>12288):continue
            i=int(l)
            assert i not in selected and t==layers[i][0] and int(b)*128==int(padded)
            assert 0<int(a)<=int(b)
            assert int(a)==(30 if t=='q8_0' else int(b))
            if 'dense' in tag:assert a==b
            selected[i]=(int(a),int(b))
        assert len(selected)==28
        row[d].update(selected_tiles=sum(a for a,b in selected.values()),
           total_tiles=sum(b for a,b in selected.values()),
           selected_MiB=sum(layers[i][1]*a/130 for i,(a,b) in selected.items())/2**20)
    if not tag.startswith('stock'):
        for d in (8192,16384):
            assert lines.count('P12 ranks updated n='+str(d))>=11
    if tag.startswith('fase13'):
        rows='\n'.join(lines)
        if 'index' not in tag and 'reuse' not in tag:
            assert 'P13 draft loaded mode='+tag.split('-')[1] in rows
            stats=re.findall(r'P13 steps=(\d+) refresh=(\d+) discard=(\d+) ms=([.0-9]+) widths=([0-9,]+) accepted=([0-9,]+)',rows)
            assert stats
            row['draft_steps']=sum(int(x[0]) for x in stats)
            row['discarded_inputs']=sum(int(x[2]) for x in stats)
            row['widths']=[sum(int(x[4].split(',')[k]) for x in stats) for k in range(4)]
            # The next begin() reports the previous request, after HTTP10.
            last=None
            units={8192:[],16384:[]}
            for line in lines:
                if line.startswith('FILL10 '):last=None
                if line.startswith('HTTP10 '):
                    bits=line.split()
                    last=int(bits[3]) if bits[2] in ('nl','verhaal','brief','water','night') and bits[3]!='0' else None
                if line.startswith('P13 steps=') and last:
                    fields=dict(e.split('=') for e in line.split()[1:])
                    units[last].append(fields)
                    last=None
            for d,items in units.items():
                assert len(items)==5
                t=z['by_run'][tag][str(d)]['all']
                total_ms=t['tokens']*1000/t['tps']
                draft_ms=sum(float(x['ms']) for x in items)
                assert 0<draft_ms<total_ms
                row[d].update(draft_ms=draft_ms,decode_ms=total_ms,draft_pct=100*draft_ms/total_ms,
                    steps=sum(int(x['steps']) for x in items),
                    widths=[sum(int(x['widths'].split(',')[k]) for x in items) for k in range(4)],
                    without_draft_estimate=t['tokens']*1000/(total_ms-draft_ms))
        cols=re.search(r'P13 columns2=(\d+) columns3=(\d+) columns4=(\d+)',rows)
        assert cols
        row['joint_launches']=list(map(int,cols.groups()))
        assert bool(sum(row['joint_launches']))==(tag.split('-')[1] in ('joint','duo','trio','mono','index','packed','reuse'))
assert all(x['mode_before']==x['mode_used']==x['mode_after'] for x in csv.DictReader((o/'driver/conditions.csv').open()))
(o/'controle.json').write_text(json.dumps(checks,indent=2)+'\n')
