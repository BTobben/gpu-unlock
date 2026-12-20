"""Recompute generation rates from real emitted IDs and elapsed times."""
if not __debug__:
    raise SystemExit('Integrity checks require Python without -O')
from pathlib import Path
import json,re,os
o=Path(os.environ['O'])
s=Path(__file__).parent
manifest=json.loads((s/'modern.json').read_text())
questions=json.loads((s/'questions.json').read_text())
log=(o/'checks/runtime.txt').read_text()
names={'q9':'Qwen3.5-9B','q4':'Qwen3.5-4B','q2':'Qwen3.5-2B','gemma':'Gemma 4 E2B-it','ministral':'Ministral 3 3B Instruct','lfm3':'LFM3-1.7B','lfm25':'LFM2.5-1.2B Instruct'}
out={}
samples=['Schrijfproeven met recente modellen','====================================','','Deze uitvoer is onbewerkt en eindigt na maximaal 128 tokens per opdracht.',
         'De antwoorden kunnen dus midden in een woord stoppen. Een korter antwoord',
         'kan een vroeg eindtoken bevatten. De snelheid zegt niets over de juistheid.','']
for p in sorted((o/'modern').glob('*.jsonl')):
    tag=p.stem;k=tag.split('-')[0]
    rows=list(map(json.loads,p.read_text().splitlines()))
    assert len(rows)==27 and all(r['tag']==tag and r['model']==k for r in rows)
    assert all(r['depth'] in (8192,16384) and not r['timings'].get('draft_n',0) for r in rows)
    assert len(set(r['prompt_digest'] for r in rows))==len(rows)
    assert all(re.fullmatch('[a-f0-9]{64}',r['prompt_digest']) for r in rows)
    logs=re.split('^[a-z][a-z0-9-]*$',('\n'+log).split('\n'+tag+'\n',1)[1],flags=re.M)[0]
    m=re.findall(r'offloaded (\d+)/(\d+) layers to GPU',logs)
    assert m,tag
    layers,n=map(int,m[-1])
    assert 0<layers<=n
    out[tag]=z=dict(name=names[k],quant=manifest[k]['quant'],offloaded=layers,layers=n)
    samples+=['',names[k]+'  ·  '+z['quant'],'-'*60]
    for depth in (8192,16384):
        q=[r for r in rows if r['depth']==depth and r['name']!='qa']
        assert [r['name'] for r in q]==['nl','verhaal','brief','water','night']
        assert len(q[0]['prefill'])==8 and q[0]['template']
        qa_depth=[r for r in rows if r['depth']==depth]
        assert len(qa_depth)==(12 if depth==8192 else 15)
        assert all(0<r['timings']['prompt_n']<=depth for r in qa_depth)
        assert all(t['prompt_n']+t['cache_n']==depth-7168+1024*i for i,t in enumerate(q[0]['prefill']))
        for r in q:
            t=r['timings']
            assert t['prompt_n']+t['cache_n']==depth
            assert len(r['ids'])==t['predicted_n'] and 1<len(r['ids'])<=128
            assert not t.get('draft_n',0) and abs((len(r['ids'])-1)*1000/t['predicted_ms']-r['rate'])<1e-6
            samples+=['',f"{depth}   ·   {r['name']}   ·   {len(r['ids'])} tokens",questions[r['name']],'',r['text']]
        timed=sum(len(r['ids'])-1 for r in q)
        ms=sum(r['timings']['predicted_ms'] for r in q)
        z[str(depth)]=dict(tps=timed*1000/ms,timed=timed,ms=ms,low=min(r['rate'] for r in q),high=max(r['rate'] for r in q),
          ended_early=[r['name'] for r in q if len(r['ids'])!=128],requests=len(q),above50=sum(r['rate']>=50 for r in q),
          tps_http=(timed+len(q))/sum(r['wall'] for r in q),
          characters_http=sum(len(r['text']) for r in q)/sum(r['wall'] for r in q))
        qa=[r for r in rows if r['depth']==depth and r['name']=='qa']
        reference=[r for r in map(json.loads,(o/'raw/stock.jsonl').read_text().splitlines()) if r['depth']==depth and 'expected' in r]
        assert len(qa)==len(reference)==(7 if depth==8192 else 10)
        mention=extended=changed=0
        for r,v in zip(qa,reference,strict=True):
            assert (r['query'],r['expected'])==(v['query'],v['expected'])
            assert r['ok']==(r['text'].strip(' .!\n').casefold()==r['expected'].casefold())
            assert r['timings']['prompt_n']+r['timings']['cache_n']==depth
            samples+=['',r['query'],'Verwacht   '+r['expected'],('Juist' if r['ok'] else 'Afwijkend')+'   '+r['text']]
            e=r.get('extended')
            cap=20 if r['query'].startswith('Noem achtereenvolgens') else 12
            assert len(r['ids'])==r['timings']['predicted_n']<=cap
            assert bool(e)==(not r['ok'] and len(r['ids'])==cap)
            if e:
                extended+=1
                assert len(e['ids'])==e['length']<=96
                assert e['same_prefix']==(e['ids'][:len(r['ids'])]==r['ids'])
                changed+=int(not e['same_prefix'])
                samples+=['Langere controle (maximaal 96 tokens)',e['text']]
            answer=e['text'] if e else r['text']
            pattern=r'\b'+r'\b[\s\S]*?\b'.join(re.escape(y) for y in r['expected'].split())+r'\b'
            mention+=int(bool(re.search(pattern,answer,flags=re.I)))
        z[str(depth)].update(qa=len(qa),correct=sum(r['ok'] for r in qa),mentions=mention,extended=extended,changed=changed)
    z['correct']=sum(z[d]['correct'] for d in ['8192','16384'])
    for metric in ('mentions','extended','changed'):z[metric]=sum(z[d][metric] for d in ['8192','16384'])
    print(tag,layers,n,z['correct'],z['mentions'],z['extended'],z['changed'],*(round(z[d]['tps'],2) for d in ['8192','16384']))
if out:
    (o/'modellen.json').write_text(json.dumps(out,indent=2)+'\n')
    (o/'Voorbeelden.txt').write_text('\n'.join(samples)+'\n')
    chart=['<svg xmlns="http://www.w3.org/2000/svg" width="1250" height="754" viewBox="0 0 1250 754" role="img"><title>Modellen op de GTX 1070 bij 8K en 16K</title><rect width="1250" height="754" fill="#fafbfa"/>']
    def txt(x,y,text,size=18,color='#162f40',weight=400,align='start'):
        chart.append(f'<text font-family="DejaVu Sans, sans-serif" font-size="{size}" fill="{color}" font-weight="{weight}" x="{x}" y="{y}" text-anchor="{align}">{text}</text>')
    def line(x,y,end,height,c):
        chart.append(f'<path d="M{x} {y}h{end}v{height}" stroke="{c}" fill="none"/>')
    txt(40,42,'GTX 1070    /    FASE 19    ·    STANDAARD LLAMA.CPP    ·    CUDA',16,'#346579',700)
    txt(40,90,'Welke modellen halen 50 tokens per seconde?',36,weight=700)
    txt(40,128,'Vijf schrijfopdrachten per contextlengte, met het eigen chatsjabloon van elk model en maximaal 128 uitvoertokens.',18)
    txt(40,185,'Model',20,weight=700);txt(302,185,'GGUF',18,weight=700);txt(414,185,'Exact',17,weight=700,align='middle')
    keys=sorted(out,key=lambda k:-out[k]['16384']['tps'])
    maxv=max(out[t][d]['tps'] for d in ('8192','16384') for t in keys)
    scale=262/(int(maxv//25+1)*25)
    for j,d in enumerate(['8192','16384']):
        x=510+j*355
        txt(x,185,'8.192 tokens' if j==0 else '16.384 tokens',20,weight=700)
        for v in (0,50,100,150,200,250):
            if v*scale>263:break
            xi=x+v*scale
            line(xi,220,0,395,'#d7dfe1')
            txt(xi,212,str(v),15,'#a6491d' if v==50 else '#465e6c',600,'middle')
        for i,k in enumerate(keys):
            r=out[k];y=250+55*i;rate=r[d]['tps']
            if j==0:
                txt(40,y+6,r['name'],18,weight=600)
                txt(298,y+6,r['quant'],15)
                txt(414,y+6,f"{r['correct']}/17",17,align='middle')
            w=rate*scale
            chart.append(f'<rect x="{x}" y="{y-13}" width="{w:.3f}" height="26" rx="3" fill="{("#09755c" if rate>=50 else "#466e88")}"/>')
            txt(x+335,y+6,f'{rate:.2f}'.replace('.',','),17,weight=700,align='end')
        chart.append(f'<path d="M{x+50*scale} 220v395" stroke="#ad4722" stroke-width="1.7" stroke-dasharray="4 4"/>')
    line(40,631,1167,0,'#d7dfe1')
    txt(40,664,'Groen betekent minstens 50 tokens/s na het eerste token. Exact telt de juiste antwoorden in het gevraagde korte formaat.',17)
    txt(40,696,'De modellen hebben verschillende woordenlijsten en kwantisaties. Eén token staat niet overal voor evenveel tekst.',17)
    txt(40,728,'De 17 documentvragen meten een beperkte taak. De bitcontrole geldt alleen voor de afzonderlijke Qwen2.5-7B-proef.',17)
    chart.append('</svg>')
    (o/'Modellen.svg').write_text('\n'.join(chart)+'\n')
