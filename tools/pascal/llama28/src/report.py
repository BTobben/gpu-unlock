"""Recompute all human-readable results from the verified phase 28 files."""
import os,json
from pathlib import Path
o=Path(os.environ['O'])
data=json.loads((o/'summary.json').read_text())
profiles=['stock','p27','p28']
depths=('8192','16384')
def fmt(x,digits=2):
    return f'{x:.{digits}f}'.replace('.',',')
def change(x,y):
    return f'{100*(x/y-1):+.1f}%'.replace('.',',')
def label(d):
    return '8K' if d=='8192' else '16K'
def table():
    yield 'Fase 28    /    Qwen3.5-4B Q4_0 op de GTX 1070    /    llama.cpp b13525'
    yield '='*78
    yield ''
    yield 'De volledige API-tijd begint vóór het versturen en eindigt na de stream.'
    yield 'De lange achtergrond is al ingelezen. Alle snelheden zijn in tokens/s.'
    yield 'Stabiel betekent hier minstens 50 bij iedere gemeten aanvraag.'
    for section,title in [('combined','Alle korte antwoorden samen'),('profiles','De oorspronkelijke serie uit fase 27, twee rondes'),('mix','Aanvullende serie met andere vragen en omgewisselde limieten')]:
        p=data[section]
        yield ''
        yield title
        yield 'Context  Uit   llama.cpp   Fase 27   Fase 28   vs. llama   vs. 27   ≥50 in 28'
        for d in depths:
            for n in (('32','64','128') if section=='profiles' else ('32','64')):
                a,b,c=[p[k][d][n]['http_tps'] for k in profiles]
                q=p['p28'][d][n]
                yield f"{label(d):>5} {n:>5} {fmt(a):>11} {fmt(b):>9} {fmt(c):>9} {change(c,a):>11} {change(c,b):>8} {q['http_above50']:>5}/{q['requests']}"
    yield ''
    yield 'Spreiding over alle korte antwoorden, per profiel'
    yield 'Context  Uit   Profiel     Min.    Max.   ≥50    TTFT ms    Decode   Te lang ms'
    for d in depths:
        for n in ('32','64'):
            for k in profiles:
                q=data['combined'][k][d][n]
                lo,hi=min(q['http_rates']),max(q['http_rates'])
                gap=q['wall_ms']-int(n)*20
                yield f"{label(d):>5} {n:>5} {k:>9} {fmt(lo):>8} {fmt(hi):>7} {q['http_above50']:>4}/{q['requests']} {fmt(q['median_ms'],1):>10} {fmt(q['tps']):>9} {fmt(gap,1):>11}"
    yield ''
    yield 'TTFT is de mediaan tot de eerste zichtbare tekst. Decode telt de tokens'
    yield 'na het eerste. De laatste kolom geeft de gemiddelde overschrijding van'
    yield '20 ms per token. De API-snelheid deelt alle uitvoertokens door de totale'
    yield 'clienttijd. In de eerste tabel wegen de vier extra aanvragen per vak'
    yield 'samen zwaarder dan de twee herhalingen uit de oorspronkelijke serie.'
    yield ''
    yield 'Hergebruik van recurrente toestanden per 10 of 16 chataanvragen'
    yield 'Profiel en reeks                Herstel 32/64    Opslag 32/64    Overgeslagen'
    for k in ('p27','p28'):
        for suffix in ('','-mix'):
            a=data['audit'][k+suffix]['side']
            loads=[sum(n==x for b,c,n in a['plans']) for x in (32,64)]
            saves=[sum(n==x for n,b,pin in a['saved']) for x in (32,64)]
            yield f"{k+suffix:<29} {loads[0]:>7}/{loads[1]:<6} {saves[0]:>9}/{saves[1]:<5} {a['avoided']:>9} tokens"
    yield ''
    yield 'Invoerverwerking voor de twee vragen met 33 gedeelde tokens'
    yield 'Gemiddelde van verhaal en night in beide rondes en de extra serie.'
    yield 'Deze aanvragen schrijven in p28 geen checkpoint op 64.'
    yield 'Context   Profiel    Prompt ms    Tot eerste tekst in ms'
    for d in depths:
        for k in profiles:
            rows=[]
            for suffix in ('','-repeat','-mix'):
                path=o/f'raw/q4-{k}-chat{suffix}-sse-clean.jsonl'
                rows.extend(x for x in map(json.loads,path.read_text().splitlines()) if str(x['depth'])==d and x['name'] in ('verhaal','night'))
            assert len(rows)==6
            prompt=sum(x['timings']['prompt_ms'] for x in rows)/len(rows)
            first=sum(x['deltas'][0] for x in rows)*1000/len(rows)
            yield f"{label(d):>5} {k:>10} {fmt(prompt,1):>12} {fmt(first,1):>25}"
    yield ''
    yield 'Losse CUDA-kernels, mediane microseconden per attentionlaag'
    yield 'Context  Query’s    Fase 27    Fase 28    Tijdwinst    Gekozen indeling'
    for row in data['attention']:
        if row['n']<=4:continue
        a,b=row['ref'],row['selected']
        method=['referentie','32 × 1 herschikt','16 × 2','8 × 4'][row['variant']]
        yield f"{label(str(row['depth'])):>5} {row['n']:>8} {fmt(a,1):>10} {fmt(b,1):>10} {fmt(100*(1-b/a),1):>10}%    {method}"
    yield ''
    yield 'Bitvergelijking van alle FP32-scores vóór sampling met de standaardserver'
    for k in ('p28','p28-mix','q4-p28-chat-boundary'):
        v=data['audit'][k]['trace'] if k in data['audit'] else data['boundaries'][k]
        yield f"{k:<23}  {v['equal_rows']:>4} rijen    {v['scores']:>11} scores"
    yield ''
    yield 'De uitkomst geldt voor deze vragen en instellingen. Zie Methode.txt voor'
    yield 'de proefopzet, Metingen.txt voor iedere afzonderlijke tijd, Antwoorden.txt'
    yield 'voor de teruggegeven teksten en checks voor de vergelijkingen per aanvraag.'
def detail():
    yield 'Alle tijden zonder scorelogging. TTFT is tijd tot eerste tekst.'
    yield 'Context   Profiel  Ronde  Vraag      Uit  In*   TTFT ms  Prompt ms  Totaal ms  Decode t/s  API t/s'
    for d in depths:
        for profile in profiles:
            for run,suf in [('1',''),('2','-repeat'),('mix','-mix')]:
                for x in map(json.loads,(o/f'raw/q4-{profile}-chat{suf}-sse-clean.jsonl').read_text().splitlines()):
                    if str(x['depth'])!=d:continue
                    t=x['timings']
                    yield f"{label(d):>5} {profile:>9} {run:>5}    {x['name']:<9} {x['limit']:>3} {t['prompt_n']:>4} {fmt(x['deltas'][0]*1000,1):>9} {fmt(t['prompt_ms'],1):>10} {fmt(x['wall']*1000,1):>10} {fmt(t['predicted_per_second']):>11} {fmt(x['limit']/x['wall']):>8}"
    yield '* In is het aantal daadwerkelijk verwerkte invoertokens na cachehergebruik.'
    yield ''
    yield 'Sessies en GPU-condities'
    for tag,v in data['diagnostics'].items():
        yield f"{tag:<35}  max. {v['temp']} °C   min. {v['free']} MiB vrij   thermische vertraging {v['thermal_us']} µs"
def answers():
    yield 'De teksten zijn afgekapt op de uitvoerlimieten.'
    for name in ('q4-stock-chat','q4-stock-chat-mix'):
        yield '\n'+name
        for x in map(json.loads,(o/f'raw/{name}.jsonl').read_text().splitlines()):
            yield f"\n{x['depth']}   {x['name']}   {x['limit']} tokens\n{'-'*56}\n{x['text']}"
for file,fn in [('Resultaten',table),('Metingen',detail),('Antwoorden',answers)]:
    (o/(file+'.txt')).write_text('\n'.join(fn())+'\n')
