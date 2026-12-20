"""Generate the Dutch performance tables from audited measurements."""
import json,os
from pathlib import Path
o=Path(os.environ['O'])
data=json.loads((o/'summary.json').read_text())
p=data['profiles']
depths=('8192','16384')
def fmt(x,digits=2):
    return f'{x:.{digits}f}'.replace('.',',')
def change(x,y):
    return f'{100*(x/y-1):+.1f}%'.replace('.',',')
def label(d):
    return '8K' if d=='8192' else '16K'
def table():
    yield 'Fase 27   /   Qwen3.5-4B Q4_0 op de GTX 1070   /   llama.cpp b13525'
    yield '='*76
    yield ''
    yield 'Tokens/s voor de hele API-aanvraag bij een ingelezen achtergrond'
    yield 'Fase 27 RAM bewaart beide toestanden op de host. Fase 27 GPU geeft het'
    yield 'checkpoint van 64 tokens voorrang in het videogeheugen.'
    yield ''
    yield 'Context   Uit   llama.cpp   Fase 26    27 RAM    27 GPU   ≥50 RAM   ≥50 GPU'
    for d in depths:
        for n in ('32','64','128'):
            a,b,c,g=[p[k][d][n]['http_tps'] for k in ('stock','p26','p27','p27gpu')]
            q=p['p27'][d][n]
            z=p['p27gpu'][d][n]
            yield f"{label(d):>5} {n:>6} {fmt(a):>11} {fmt(b):>9} {fmt(c):>9} {fmt(g):>9} {q['http_above50']:>7}/{q['requests']} {z['http_above50']:>7}/{z['requests']}"
    yield ''
    yield 'Verschillen bij korte antwoorden en overschrijding van het tijdsbudget*'
    yield 'Context   Uit  Profiel   vs. llama   vs. 26    Tijd*   Ronde 1    Ronde 2'
    for d in depths:
        for n in ('32','64'):
            a,b=[p[k][d][n]['http_tps'] for k in ('stock','p26')]
            for k in ('p27','p27gpu'):
                q=p[k][d][n]
                c=q['http_tps']
                gap=q['wall_ms']-int(n)*20
                x,y=q['http_rates']
                yield f"{label(d):>5} {n:>6} {k:>8} {change(c,a):>11} {change(c,b):>8} {fmt(gap,1):>7} {fmt(x):>10} {fmt(y):>10}"
    yield '* In ms boven het budget van 20 ms per token. Negatief betekent tijd over.'
    yield '  De twee laatste kolommen geven de API-snelheid per ronde in tokens/s.'
    yield ''
    yield 'Tijd tot de eerste zichtbare tekst in ms, mediaan per antwoordlengte'
    yield 'Context   Uit   llama.cpp   Fase 26    27 RAM    27 GPU'
    for d in depths:
        for n in ('32','64'):
            a,b,c,g=[p[k][d][n]['median_ms'] for k in ('stock','p26','p27','p27gpu')]
            yield f"{label(d):>5} {n:>6} {fmt(a,1):>11} {fmt(b,1):>9} {fmt(c,1):>9} {fmt(g,1):>9}"
    yield ''
    yield 'Alleen genereren vanaf het eerste token in tokens/s'
    yield 'Context   Uit   llama.cpp   Fase 26    27 RAM    27 GPU'
    for d in depths:
        for n in ('32','64','128'):
            a,b,c,g=[p[k][d][n]['tps'] for k in ('stock','p26','p27','p27gpu')]
            yield f"{label(d):>5} {n:>6} {fmt(a):>11} {fmt(b):>9} {fmt(c):>9} {fmt(g):>9}"
    yield ''
    yield 'Twee afzonderlijke sessies per profiel. Per sessie en context één vraag'
    yield 'van 32, één van 64 en drie van 128 uitvoertokens. De API-snelheid deelt'
    yield 'het totale aantal uitvoertokens door de totale verstreken clienttijd.'
    yield 'De wachttijd voor de eerste tekst zit daarin. Een koude start en de'
    yield 'eerste verwerking van de gedeelde achtergrond vallen buiten die tijd.'
    yield ''
    yield 'Controle van de scores vóór sampling'
    for k in ('stock','p26','p27','p27gpu'):
        t=data['audit'][k]['trace']
        yield f"{k:<7} {t['equal_rows']}/{t['rows']} rijen   {t['sha256']}"
    for k,v in data['boundaries'].items():
        yield f"{k}   {v['equal_rows']} rijen   {v['sha256']}"
    yield 'Een gelijke scorecontrole geldt voor de geteste invoer en instellingen.'
    yield 'De proef kan geen algemene garantie voor andere invoer geven.'
    yield ''
    yield 'De afzonderlijke vragen en tijden staan in Metingen.txt. De precieze'
    yield 'werkwijze en beperkingen staan in Methode.txt.'
def detail():
    yield 'Alle tijdmetingen zonder scorelogging. TTFT is tijd tot eerste tekst.'
    yield 'Context  Profiel  Ronde  Vraag      Uit  In*   TTFT ms  Prompt ms  Totaal ms  Decode t/s  API t/s'
    for d in depths:
        for profile in ('stock','p26','p27','p27gpu'):
            for r,suf in enumerate(('','-repeat'),1):
                tag='q4-p27-chat-device' if profile=='p27gpu' else 'q4-'+profile+'-chat'
                for x in map(json.loads,(o/f'raw/{tag}{suf}-sse-clean.jsonl').read_text().splitlines()):
                    if str(x['depth'])!=d:continue
                    t=x['timings']
                    yield f"{label(d):>5} {profile:>9} {r:>5}    {x['name']:<9} {x['limit']:>3} {t['prompt_n']:>4} {fmt(x['deltas'][0]*1000,1):>9} {fmt(t['prompt_ms'],1):>10} {fmt(x['wall']*1000,1):>10} {fmt(t['predicted_per_second']):>11} {fmt(x['limit']/x['wall']):>8}"
    yield '* In is het aantal daadwerkelijk verwerkte invoertokens na cachehergebruik.'
    yield ''
    yield 'Sessies en GPU-condities'
    for tag,v in data['diagnostics'].items():
        yield f"{tag:<35}  max. {v['temp']} °C   min. {v['free']} MiB vrij   thermische vertraging {v['thermal_us']} µs"
    yield ''
    yield 'Hergebruik van het checkpoint van 64 tokens in het videogeheugen'
    for tag in ('q4-p27-chat-device-sse-clean','q4-p27-chat-device-repeat-sse-clean'):
        side=data['diagnostics'][tag]['side']
        writes,reads,header=side['device'][0]
        yield f"{tag}    {writes}/8 keer geschreven, {reads}/2 keer gelezen op de GPU."
        for b in (8064,16256):
            on_gpu=not [flag for n,base,flag in side['saved'] if n==64 and base==b][-1]
            yield f"  Laatste herstel op {b+128} invoertokens uit " + ('videogeheugen' if on_gpu else 'werkgeheugen')
def answers():
    yield 'Gelijke teksten bij dezelfde uitvoerlimieten. De uitvoer is afgekapt op de limiet.'
    for x in map(json.loads,(o/'raw/q4-stock-chat.jsonl').read_text().splitlines()):
        yield f"\n{x['depth']}   {x['name']}   {x['limit']} tokens\n{'-'*56}\n{x['text']}"
for file,fn in [('Resultaten',table),('Metingen',detail),('Antwoorden',answers)]:
    (o/(file+'.txt')).write_text('\n'.join(fn())+'\n')
