"""Regenerate the Dutch tables and the short report from verified measurements."""
import os,json,csv,statistics
from pathlib import Path
o=Path(os.environ['O'])
data=json.loads((o/'summary.json').read_text())
profiles=['stock','p27','p28','p29']
depths=('8192','16384')
def fmt(x,digits=2):
    return f'{x:.{digits}f}'.replace('.',',')
def change(x,y):
    return f'{100*(x/y-1):+.1f}%'.replace('.',',')
def label(d):
    return '8K' if d=='8192' else '16K'
def count(x):
    return f'{x:,}'.replace(',','.')
def rates(section):
    p=data[section]
    yield 'Pos.   Uit  llama.cpp  Fase 27  Fase 28  Fase 29  vs. basis   vs. 27   vs. 28   ≥50 in 29'
    for d in depths:
        for n in (('32','64','128') if section=='profiles' else ('32','64')):
            a,b,c,z=[p[k][d][n]['http_tps'] for k in profiles]
            q=p['p29'][d][n]
            yield f"{label(d):>4} {n:>5} {fmt(a):>10} {fmt(b):>8} {fmt(c):>8} {fmt(z):>8} {change(z,a):>10} {change(z,b):>8} {change(z,c):>8} {q['http_above50']:>6}/{q['requests']}"
def ttft():
    yield 'Tijd tot de eerste zichtbare tekst bij korte antwoorden, mediaan in ms'
    yield 'Pos.  llama.cpp  Fase 27  Fase 28  Fase 29   vs. 28'
    for d in depths:
        a,b,c,z=[data['combined'][k][d]['short']['median_ms'] for k in profiles]
        yield f"{label(d):>4} {fmt(a,1):>10} {fmt(b,1):>8} {fmt(c,1):>8} {fmt(z,1):>8} {change(z,c):>8}"
def paired(k):
    def cases(profile):
        for suffix in ('','-repeat','-mix'):
            tag=f'q4-{profile}-chat{suffix}-sse-clean'
            for r in map(json.loads,(o/f'raw/{tag}.jsonl').read_text().splitlines()):
                if r['limit']<128:yield r
    pairs=list(zip(cases(k),cases('p29'),strict=True))
    assert len(pairs)==24
    assert all((a['prompt_digest'],a['limit'],a['text'])==(b['prompt_digest'],b['limit'],b['text']) for a,b in pairs)
    return sum(a['deltas'][0]>b['deltas'][0] for a,b in pairs),sum(a['wall']>b['wall'] for a,b in pairs)
def summary():
    yield 'Fase 29    /    Qwen3.5-4B Q4_0 op de GTX 1070    /    llama.cpp b13525'
    yield '='*86
    yield ''
    short=[data['combined']['p29'][d][n] for d in depths for n in ('32','64')]
    hits=sum(x['http_above50'] for x in short)
    total=sum(x['requests'] for x in short)
    yield f'{hits} van {total} korte aanvragen haalden 50 tokens/s over de volledige lokale API-aanvraag.'
    yield 'De lange achtergrond was al ingelezen. Stabiel vereist hier minstens 50 bij elke aanvraag.'
    yield 'De tabel geeft het totale aantal uitvoertokens gedeeld door de totale clienttijd.'
    yield 'De percentages vergelijken fase 29 met de drie opnieuw gemeten referenties.'
    yield ''
    yield from rates('combined')
    yield ''
    yield from ttft()
    yield ''
    first,done=paired('p28')
    yield f'Bij {first} van de 24 korte aanvragen leverde fase 29 eerder tekst dan fase 28.'
    yield f'Bij {done} van de 24 was ook de hele stream eerder klaar.'
    yield ''
    yield 'Waar gaat de tijd naartoe? Gemiddelde per aanvraag in fase 29'
    yield 'Pos.   Uit    TTFT ms    Rest ms    Totaal ms    Budget ms    Decode tokens/s'
    for d in depths:
        for n in ('32','64'):
            q=data['combined']['p29'][d][n]
            yield f"{label(d):>4} {n:>5} {fmt(q['mean_ms'],1):>10} {fmt(q['wall_ms']-q['mean_ms'],1):>10} {fmt(q['wall_ms'],1):>12} {int(n)*20:>12} {fmt(q['tps']):>18}"
    yield ''
    yield 'De rest duurt van de eerste tekst tot het einde van de stream. De laatste kolom'
    yield 'gebruikt de servertijd voor de uitvoertokens na het eerste. TTFT is inclusief HTTP.'
    yield ''
    yield 'Precisie en werking'
    a=[data['audit'][k]['trace'] for k in ('p29','p29-mix')]+[data['boundaries']['q4-p29-chat-boundary']]
    yield f"Alle {count(sum(x['equal_rows'] for x in a))} rijen met samen {count(sum(x['scores'] for x in a))} FP32-scores waren bitgelijk aan llama.cpp."
    sides=[data['audit'][k]['side'] for k in ('p29','p29-mix')]+[a[-1]['side']]
    yield f"De afzonderlijke matvec-controle vergeleek {count(sum(x['mat_values'] for x in sides))} waarden met de native CUDA-berekening."
    yield 'De scorecontrole omvat ook de opbouw van de context en de grensgevallen.'
    yield 'De geteste teksten bleven gelijk. Dit bewijst geen gelijkheid voor alle invoer.'
    api=json.loads((o/'checks/api-q4-p29.json').read_text())
    bad=[x for x in api['checks'] if x['code'] not in x['text']]
    for r in bad:
        yield f"Beide servers gaven bij de controlevraag over {r['code']} hetzelfde onjuiste antwoord “{r['text']}”."
    yield ''
    yield 'De tabellen in Metingen.txt splitsen de rondes, matvec en checkpointkosten uit.'
    yield 'Methode.txt beschrijft de testgrenzen en wat wel en niet gemeten is.'
def detail():
    yield 'Fase 29    /    Deelmetingen'
    for section,title in [('profiles','Oorspronkelijke serie, twee rondes met dezelfde vragen'),('mix','Aanvullende serie, andere vragen en omgewisselde limieten')]:
        yield ''
        yield title
        yield from rates(section)
    yield ''
    yield 'Korte antwoorden samen, zes aanvragen per regel'
    yield 'Pos.   Uit   Profiel     Min.    Max.    ≥50   Mediane TTFT ms    Decode t/s    Boven budget ms'
    for d in depths:
        for n in ('32','64'):
            for k in profiles:
                q=data['combined'][k][d][n]
                lo,hi=min(q['http_rates']),max(q['http_rates'])
                yield f"{label(d):>4} {n:>5} {k:>9} {fmt(lo):>8} {fmt(hi):>7} {q['http_above50']:>5}/{q['requests']} {fmt(q['median_ms'],1):>16} {fmt(q['tps']):>13} {fmt(q['wall_ms']-int(n)*20,1):>18}"
    yield ''
    yield 'Gelijke vragen en antwoordlengtes per ronde, 24 paren per vergelijking'
    for k in ('stock','p27','p28'):
        first,done=paired(k)
        yield f'Fase 29 tegen {k:>5}      {first:>2} keer eerder tekst     {done:>2} keer eerder klaar'
    yield ''
    yield 'Alle korte aanvragen gegroepeerd per profiel. Vers, TTFT en snelheid zijn'
    yield 'respectievelijk opnieuw verwerkte invoertokens, milliseconden en API-tokens/s.'
    yield 'Profiel   Serie   Pos.  Vraag     Uit   Vers   TTFT ms  Tokens/s'
    for k in profiles:
        for series,suffix in [('eerste',''),('tweede','-repeat'),('mix','-mix')]:
            tag=f'q4-{k}-chat{suffix}-sse-clean'
            for r in map(json.loads,(o/f'raw/{tag}.jsonl').read_text().splitlines()):
                if r['limit']>64:continue
                yield f"{k:<8} {series:<7} {label(str(r['depth'])):>4}  {r['name']:<8} {r['limit']:>4} {r['timings']['prompt_n']:>6} {fmt(1000*r['deltas'][0],1):>9} {fmt(r['limit']/r['wall']):>9}"
    yield ''
    yield 'CUDA-microproef, mediaan van negen rondes in microseconden, gelijke invoer'
    yield 'Native betekent de standaard MMVQ-kernel. Fase 28 gebruikt deze bij vier tokens.'
    yield 'Kolommen  Rijen  Tokens    Native   Fase 28   Fase 29    Tijd vs. 28    Variant'
    for r in data['native']:
        a=r['times']
        base=a.get('p28',a['native'])
        z=a[r['chosen']]
        width=r['blocks']*(256 if r['blocks']==10 else 32)
        yield f"{width:>8} {r['rows']:>6} {r['tokens']:>7} {fmt(a['native']):>9} {fmt(base):>9} {fmt(z):>9} {change(z,base):>14}    {r['chosen']}"
    yield ''
    yield 'De keuze is gebaseerd op de eerste proef in checks/micro29.csv. De bovenstaande'
    yield 'tabel toont de onafhankelijke herhaling met llama.cpp in checks/native29.csv.'
    yield 'Na de langere Q6_K-proef bleef de uitvoerkernel van fase 28 behouden.'
    yield ''
    yield 'Extra Q6_K-proef met 41 rondes van 17 aanroepen per variant'
    for k in ('p28','aligned1'):
        r=data['head'][k]
        yield f"{k:<10}  gemiddelde {fmt(r['mean'])} µs, mediaan {fmt(r['median'])} µs"
    yield ''
    yield 'Geheugenverkeer per proces van fase 29, berekend uit de uitvoertellers'
    for suffix in ('','-repeat','-mix'):
        tag=f'q4-p29-chat{suffix}-sse-clean'
        q=data['diagnostics'][tag]['side']
        yield f"{tag}    {count(q['packed'])} B eenmalige kopie vermeden, {q['deferred']} snapshots uitgesteld ({count(q['bytes_saved'])} B)."
    yield 'Dit zijn logische kopiegroottes. Het betreft geen vermindering van de gereserveerde VRAM.'
    yield ''
    rows=list(csv.DictReader((o/'driver/sensors.csv').open()))
    runs=list(csv.DictReader((o/'driver/conditions.csv').open()))
    yield f"Tijdens de {len(runs)} afgeronde proeven was de hoogste temperatuur {max(int(x['temp_C']) for x in rows)} °C en bleef minstens {min(int(x['free_MiB']) for x in rows)} MiB VRAM vrij."
    yield f"De thermische vertragingsteller nam in totaal toe met {sum(int(x['thermal_us']) for x in runs)} microseconden."
for name,fn in [('Resultaten',summary),('Metingen',detail)]:
    (o/(name+'.txt')).write_text('\n'.join(fn())+'\n')
