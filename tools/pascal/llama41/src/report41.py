"""Recompute client wall time, hit rates, startup delay and decode separately."""
from verify41 import root,all_checks,profiles,rows,st
import json
d=all_checks()
def write(name,lines):
    (root/(name+'.txt')).write_text('\n'.join(lines)+'\n')
def fmt(x,n=2):
    return f'{x:.{n}f}'.replace('.',',')
def gain(x,y):
    return f'{(x/y-1)*100:+.1f}%'.replace('.',',')
def profile(p):
    return {'stock':'llama.cpp','p40':'Fase 40','tail41':'Vier','p41':'Fase 41'}[p]
out=['FASE 41    |    Qwen3.5-4B Q4_0    |    GTX 1070','',
     'API-doorvoer in tokens/s, inclusief wachttijd en streaming tot het DONE-bericht.',
     'Drie rondes. De achtergrond is warm. Nieuw en herhaald tellen elk zes verzoeken.',
     'TTFT is de mediane tijd tot de eerste zichtbare tekst in milliseconden.','']
detail=['Afzonderlijke API-verzoeken. Nieuwe vraag en herhaling bij warme achtergrond.','',
        'Ronde  Context  Profiel    Vraag       Tokens   TTFT ms    Tijd ms   API t/s   Prompt   Cache']
gpu=['GPU tijdens de API-proeven, gemeten per proces en voor de hele kaart.','',
     'Ronde  Profiel    Server 8K/16K MiB   Min vrij MiB   Max °C   Extern SM gem./max   Thermisch µs']
for i,run in enumerate(d['runs'],1):
    for p,v in run.items():
        ext=v['external']
        gpu.append(f"{i:>4}   {profile(p):10}  {v['8192']['server_mib']:>6} / {v['16384']['server_mib']:<6} {v['min_free']:>11} {v['peak']:>9} {fmt(ext['mean_sm'],1):>10}% / {ext['sm']:>3}% {v['thermal_us']:>12}")
        file=(root if i==1 else root/f'repeat{i}')/'raw'/f'q4-{p}-chat-wide-clean.jsonl'
        for r in rows(file):
            if r['stage']=='audit':continue
            u,t=r['usage'],r['timings']
            stage='nieuw' if r['stage']=='first' else 'herhaald'
            detail.append(f"{i:>4} {r['depth']:>8}   {profile(p):10} {stage:10} {u['completion_tokens']:>6} {fmt(1000*r['deltas'][0],1):>9} {fmt(1000*r['wall'],1):>10} {fmt(u['completion_tokens']/r['wall']):>9} {t['prompt_n']:>8} {t['cache_n']:>7}")
for depth in ('8192','16384'):
    out += [f"{depth} invoertokens",'Profiel       API   Nieuw   Herhaald   TTFT nieuw/herh.   Decode   ≥50   Minimum']
    v={p:d['aggregate'][p][depth] for p in profiles('q4')}
    for p,a in v.items():
        out.append(f"{profile(p):10} {fmt(a['api']):>6} {fmt(a['first']):>7} {fmt(a['repeat']):>10} {fmt(a['tt_first'],1):>9} / {fmt(a['tt_repeat'],1):>5} {fmt(a['decode']):>9}   {a['hits']}/12 {fmt(min(a['rates'])):>9}")
    a=v['p41']
    for p in ('stock','p40'):
        out.append(f"Fase 41 tegenover {profile(p)}   totaal {gain(a['api'],v[p]['api'])}   nieuw {gain(a['first'],v[p]['first'])}   herhaald {gain(a['repeat'],v[p]['repeat'])}")
    for idx,stage in enumerate(('Nieuw','Herhaald')):
        rates=[r for i,r in enumerate(a['rates']) if (i%4)//2==idx]
        out.append(f"{stage} in fase 41   {sum(r>=50 for r in rates)}/6 op of boven 50   bereik {fmt(min(rates))} tot {fmt(max(rates))} tokens/s")
    out.append('')
out+=['Vier voegt aan fase 40 de nieuwe vierkolomskernels toe. Fase 41 gebruikt',
      'ook de aangepaste promptkernels en de cache. De kolom Decode sluit het',
      'eerste uitvoertoken en de tijd voor de prompt uit. Zie ook Metingen.txt.']
write('Resultaten',out)
write('Metingen',detail)
write('GPU',gpu+['','Server toont de hoogste gemeten waarde tijdens de getimede vensters.',
    'Min vrij en Max °C omvatten de hele run. Andere processen zijn bemonsterd',
    'tot één seconde na elk getimed verzoek. Korte pieken kunnen gemist zijn.'])
(root/'samenvatting.json').write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
print('\n'.join(out))
budget=['Hoeveel tijd blijft er over voor het eerste token bij 50 tokens/s?','',
        'Fase 41 met warme achtergrond. Tijd in milliseconden, gemiddelden per groep.',
        'De grens is de toegestane totale tijd min de gemeten tijd na de eerste tekst.',
        'Tekort is het verschil tussen de werkelijke en de toegestane totale tijd.',
        'Een negatief tekort betekent dat er gemiddeld tijd over was.','',
        'Context  Vraag      Tokens   Gemeten TTFT   Grens TTFT   Tekort   ≥50']
raw=[r for q in (root,root/'repeat2',root/'repeat3') for r in rows(q/'raw/q4-p41-chat-wide-clean.jsonl')]
for depth in (8192,16384):
    for stage in ('first','second'):
        for n in (32,64):
            q=[x for x in raw if x['stage']==stage and x['depth']==depth and x['limit']==n]
            assert len(q)==3
            wall=1000*st.mean(x['wall'] for x in q)
            start=1000*st.mean(x['deltas'][0] for x in q)
            ok=sum(n/x['wall']>=50 for x in q)
            name='nieuw' if stage=='first' else 'herhaald'
            budget.append(f"{depth:>7}  {name:10} {n:>5} {fmt(start,1):>14} {fmt(n*20-wall+start,1):>12} {fmt(wall-n*20,1):>8}   {ok}/3")
write('Tijdbudget',budget)
lines=['CUDA-metingen op de GTX 1070. Alle tijden zijn medianen.','',
       'GPU-tijd van de modelberekening in ms, exclusief de API en het herstel',
       'van het eerdere checkpoint. De laatste vier invoertokens zijn uitgesplitst.',
       'Profiel     Context    49 tokens    51 tokens    4 nieuw    4 herhaald']
for name,ds in d['kernels']['clocks'].items():
    label='Fase 40' if name=='probe41' else 'Fase 41'
    for depth,x in ds.items():
        lines.append(f"{label:10} {depth:>7} {fmt(x['49']):>12} {fmt(x['51']):>12} {fmt(x['new']):>10} {fmt(x['repeat']):>13}")
for name,title in [('four','Laatste vier tokens, synthetische Q4_0-matrices, 21 rondes van 16 lanceringen.'),
                   ('prompt','Prompt op het model, Q4_0, 15 rondes van 8 lanceringen, native breedte 64.')]:
    lines += ['',title,'Breedte  Rijen  Tokens   Native µs   Gekozen µs   Snelheidswinst']
    for shape,(base,chosen) in sorted(d['kernels'][name].items()):
        k,r,n=(shape+' 4').split()[:3]
        lines.append(f"{k:>7} {r:>6} {n:>7} {fmt(base):>11} {fmt(chosen):>12} {gain(base,chosen):>15}")
lines+=['','Snelheidswinst is de verhouding tussen de twee tijden min één.',
        'De losse kernels meten een deel van het werk per verzoek. De API-metingen',
        'in Resultaten.txt omvatten ook alle overige lagen en gegevensoverdrachten.']
write('Kernels',lines)
rounds=['Snelheid per ronde in tokens/s. Elke cel omvat twee nieuwe en twee herhaalde',
        'vragen per context. De volgorde hieronder volgt de meetvolgorde van de profielen.','',
        'Ronde  Profiel       8K      16K     8K nieuw/herhaald     16K nieuw/herhaald']
for i,order in enumerate([('stock','p40','tail41','p41'),('p41','tail41','p40','stock'),('tail41','stock','p41','p40')],1):
    for p in order:
        a,b=[d['runs'][i-1][p][str(depth)] for depth in (8192,16384)]
        rounds.append(f"{i:>4}   {profile(p):10} {fmt(a['api']):>6} {fmt(b['api']):>8} {fmt(a['first']):>10} / {fmt(a['repeat']):>6} {fmt(b['first']):>13} / {fmt(b['repeat']):>6}")
write('Rondes',rounds)
latency=['Wachttijd en doorvoer bij nieuwe en herhaalde vragen, per antwoordlengte.','',
         'Gemiddelden in ms over drie rondes. Prompt is de servermeting prompt_ms.',
         'Rest is het verschil tussen de eerste zichtbare tekst en deze meting.',
         'Daarin vallen onder meer verzoekverwerking, sampling en streaming.',
         'Het is geen afzonderlijke meting van de netwerk- of processortijd.','',
         'Context   Profiel     Vraag        Tokens  Prompt    Rest    TTFT    API t/s   ≥50']
for depth in (8192,16384):
    for stage in ('first','second'):
        for n in (32,64):
            for p in profiles('q4'):
                q=[r for folder in (root,root/'repeat2',root/'repeat3')
                   for r in rows(folder/'raw'/f'q4-{p}-chat-wide-clean.jsonl')
                   if r['depth']==depth and r['stage']==stage and r['limit']==n]
                assert len(q)==3
                prompt=st.mean(r['timings']['prompt_ms'] for r in q)
                ttft=1000*st.mean(r['deltas'][0] for r in q)
                api=n/st.mean(r['wall'] for r in q)
                ok=sum(n/r['wall']>=50 for r in q)
                name='nieuw' if stage=='first' else 'herhaald'
                latency.append(f"{depth:>7}   {profile(p):10}  {name:10} {n:>7} {fmt(prompt,1):>7} {fmt(ttft-prompt,1):>7} {fmt(ttft,1):>7} {fmt(api):>10}   {ok}/3")
            latency.append('')
write('Wachttijd',latency)
