"""Recompute client wall time, hit rates, startup delay and decode separately."""
from verify40 import root,all_checks,profiles,rows,st
import json
d=all_checks()
def write(name,lines):
    (root/(name+'.txt')).write_text('\n'.join(lines)+'\n')
def fmt(x,n=2):
    return f'{x:.{n}f}'.replace('.',',')
def gain(x,y):
    return f'{(x/y-1)*100:+.1f}%'.replace('.',',')
def profile(p):
    return {'stock':'llama.cpp','p39':'Fase 39','core40':'Fijn','p40':'Fase 40'}[p]
out=['FASE 40    |    Qwen3.5-4B Q4_0    |    GTX 1070','',
     'API-doorvoer in tokens/s, inclusief wachttijd en streaming tot het DONE-bericht.',
     'Twee rondes. De achtergrond is warm. Nieuw en herhaald tellen elk vier verzoeken.',
     'TTFT is de mediane tijd tot de eerste zichtbare tekst in milliseconden.','']
detail=['Afzonderlijke API-verzoeken. Nieuwe vraag en herhaling bij warme achtergrond.','',
        'Ronde  Context  Profiel    Vraag       Tokens   TTFT ms    Tijd ms   API t/s   Prompt   Cache']
gpu=['GPU tijdens de API-proeven, gemeten per proces en voor de hele kaart.','',
     'Ronde  Profiel    Server 8K/16K MiB   Min vrij MiB   Max °C   Extern SM gem./max   Thermisch µs']
for i,run in enumerate(d['runs'],1):
    for p,v in run.items():
        ext=v['external']
        gpu.append(f"{i:>4}   {profile(p):10}  {v['8192']['server_mib']:>6} / {v['16384']['server_mib']:<6} {v['min_free']:>11} {v['peak']:>9} {fmt(ext['mean_sm'],1):>10}% / {ext['sm']:>3}% {v['thermal_us']:>12}")
        file=(root if i==1 else root/'repeat2')/'raw'/f'q4-{p}-chat-wide-clean.jsonl'
        for r in rows(file):
            if r['stage']=='audit':continue
            u,t=r['usage'],r['timings']
            stage='nieuw' if r['stage']=='first' else 'herhaald'
            detail.append(f"{i:>4} {r['depth']:>8}   {profile(p):10} {stage:10} {u['completion_tokens']:>6} {fmt(1000*r['deltas'][0],1):>9} {fmt(1000*r['wall'],1):>10} {fmt(u['completion_tokens']/r['wall']):>9} {t['prompt_n']:>8} {t['cache_n']:>7}")
for depth in ('8192','16384'):
    out += [f"{depth} invoertokens",'Profiel       API   Nieuw   Herhaald   TTFT nieuw/herh.   Decode   ≥50   Minimum']
    v={p:d['aggregate'][p][depth] for p in profiles('q4')}
    for p,a in v.items():
        out.append(f"{profile(p):10} {fmt(a['api']):>6} {fmt(a['first']):>7} {fmt(a['repeat']):>10} {fmt(a['tt_first'],1):>9} / {fmt(a['tt_repeat'],1):>5} {fmt(a['decode']):>9}   {a['hits']}/8 {fmt(min(a['rates'])):>9}")
    a=v['p40']
    for p in ('stock','p39'):
        out.append(f"Fase 40 tegenover {profile(p)}   totaal {gain(a['api'],v[p]['api'])}   nieuw {gain(a['first'],v[p]['first'])}   herhaald {gain(a['repeat'],v[p]['repeat'])}")
    for idx,stage in enumerate(('Nieuw','Herhaald')):
        rates=[r for i,r in enumerate(a['rates']) if (i%4)//2==idx]
        out.append(f"{stage} in fase 40   {sum(r>=50 for r in rates)}/4 op of boven 50   bereik {fmt(min(rates))} tot {fmt(max(rates))} tokens/s")
    out.append('')
out+=['Fijn gebruikt alleen de extra recurrente hervatpunten. Fase 40 voegt daar',
      'het hergebruik van twee invoertoestanden aan toe. De kolom Decode sluit het',
      'eerste uitvoertoken en de tijd voor de prompt uit. Zie ook Metingen.txt.']
write('Resultaten',out)
write('Metingen',detail)
write('GPU',gpu+['','Server toont de hoogste gemeten waarde tijdens de getimede vensters.',
    'Min vrij en Max °C omvatten de hele run. Andere processen zijn bemonsterd',
    'tot één seconde na elk getimed verzoek. Korte pieken kunnen gemist zijn.'])
(root/'samenvatting.json').write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
print('\n'.join(out))
budget=['Hoeveel tijd blijft er over voor het eerste token bij 50 tokens/s?','',
        'Fase 40 met warme achtergrond. Tijd in milliseconden, gemiddelden per groep.',
        'De grens is de toegestane totale tijd min de gemeten tijd na de eerste tekst.',
        'Tekort is het verschil tussen de werkelijke en de toegestane totale tijd.',
        'Een negatief tekort betekent dat er gemiddeld tijd over was.','',
        'Context  Vraag      Tokens   Gemeten TTFT   Grens TTFT   Tekort   ≥50']
raw=[r for q in (root,root/'repeat2') for r in rows(q/'raw/q4-p40-chat-wide-clean.jsonl')]
for depth in (8192,16384):
    for stage in ('first','second'):
        for n in (32,64):
            q=[x for x in raw if x['stage']==stage and x['depth']==depth and x['limit']==n]
            assert len(q)==2
            wall=1000*st.mean(x['wall'] for x in q)
            start=1000*st.mean(x['deltas'][0] for x in q)
            ok=sum(n/x['wall']>=50 for x in q)
            name='nieuw' if stage=='first' else 'herhaald'
            budget.append(f"{depth:>7}  {name:10} {n:>5} {fmt(start,1):>14} {fmt(n*20-wall+start,1):>12} {fmt(wall-n*20,1):>8}   {ok}/2")
write('Tijdbudget',budget)
