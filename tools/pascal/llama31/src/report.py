"""Regenerate the Dutch tables and the short report from verified measurements."""
import os,json,csv,statistics
from pathlib import Path
o=Path(os.environ['O'])
data=json.loads((o/'summary.json').read_text())
profiles=['stock','p30','p31']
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
    yield 'Pos.   Uit  llama.cpp  Fase 30  Fase 31  vs. basis   vs. 30   ≥50 in 31'
    for d in depths:
        for n in (('32','64','128') if section=='profiles' else ('32','64')):
            a,c,z=[p[k][d][n]['http_tps'] for k in profiles]
            q=p['p31'][d][n]
            yield f"{label(d):>4} {n:>5} {fmt(a):>10} {fmt(c):>8} {fmt(z):>8} {change(z,a):>10} {change(z,c):>8} {q['http_above50']:>6}/{q['requests']}"
def ttft():
    yield 'Tijd tot de eerste zichtbare tekst bij korte antwoorden, mediaan in ms'
    yield 'Pos.  llama.cpp  Fase 30  Fase 31   vs. 30'
    for d in depths:
        a,c,z=[data['combined'][k][d]['short']['median_ms'] for k in profiles]
        yield f"{label(d):>4} {fmt(a,1):>10} {fmt(c,1):>8} {fmt(z,1):>8} {change(z,c):>8}"
def paired(k):
    def cases(profile):
        for suffix in ('','-repeat','-mix'):
            tag=f'q4-{profile}-chat{suffix}-sse-clean'
            for r in map(json.loads,(o/f'raw/{tag}.jsonl').read_text().splitlines()):
                if r['limit']<128:yield r
    pairs=list(zip(cases(k),cases('p31'),strict=True))
    assert len(pairs)==24
    assert all((a['prompt_digest'],a['limit'],a['text'])==(b['prompt_digest'],b['limit'],b['text']) for a,b in pairs)
    return sum(a['deltas'][0]>b['deltas'][0] for a,b in pairs),sum(a['wall']>b['wall'] for a,b in pairs)
def summary():
    yield 'Fase 31    /    Qwen3.5-4B Q4_0 op de GTX 1070    /    llama.cpp b13525'
    yield '='*86
    yield ''
    short=[data['combined']['p31'][d][n] for d in depths for n in ('32','64')]
    hits=sum(x['http_above50'] for x in short)
    total=sum(x['requests'] for x in short)
    yield f'{hits} van {total} korte aanvragen haalden 50 tokens/s over de volledige lokale API-aanvraag.'
    baseline,previous=[sum(data['combined'][k][d][n]['http_above50'] for d in depths for n in ('32','64')) for k in ('stock','p30')]
    yield f'Fase 30 haalde de grens bij {previous} van de {total} aanvragen en standaard llama.cpp bij {baseline}.'
    yield 'De lange achtergrond was al ingelezen. Stabiel vereist hier minstens 50 bij elke aanvraag.'
    yield 'De tabel geeft het totale aantal uitvoertokens gedeeld door de totale clienttijd.'
    yield 'De percentages vergelijken fase 31 met de twee opnieuw gemeten referenties.'
    yield ''
    yield from rates('combined')
    yield ''
    yield 'Controle met langere antwoorden, zelfde eenheid en kolomvolgorde'
    for line in rates('profiles'):
        if '128' in line.split()[:2]:yield line
    yield ''
    yield from ttft()
    yield ''
    first,done=paired('p30')
    yield f'Bij {first} van de 24 korte aanvragen leverde fase 31 eerder tekst dan fase 30.'
    yield f'Bij {done} van de 24 was de hele stream eerder klaar.'
    yield ''
    yield 'Waar gaat de tijd naartoe? Gemiddelde per aanvraag in fase 31'
    yield 'Pos.   Uit    TTFT ms    Rest ms    Totaal ms    Budget ms    Decode tokens/s'
    for d in depths:
        for n in ('32','64'):
            q=data['combined']['p31'][d][n]
            yield f"{label(d):>4} {n:>5} {fmt(q['mean_ms'],1):>10} {fmt(q['wall_ms']-q['mean_ms'],1):>10} {fmt(q['wall_ms'],1):>12} {int(n)*20:>12} {fmt(q['tps']):>18}"
    yield ''
    yield 'De rest duurt van de eerste tekst tot het einde van de stream. De laatste kolom'
    yield 'gebruikt de servertijd voor de uitvoertokens na het eerste. TTFT is inclusief HTTP.'
    yield ''
    yield 'Hoeveel tijd kan er naar de eerste tekst gaan bij dezelfde resterende streamtijd?'
    yield 'Pos.   Uit  TTFT-budget ms   Gemeten ms   Grootste overschrijding hele aanvraag ms'
    for d in depths:
        for n in ('32','64'):
            q=data['combined']['p31'][d][n]
            budget=int(n)*20-(q['wall_ms']-q['mean_ms'])
            over=max(0,1000*int(n)/min(q['http_rates'])-int(n)*20)
            yield f"{label(d):>4} {n:>5} {fmt(budget,1):>15} {fmt(q['mean_ms'],1):>12} {fmt(over,1):>40}"
    yield 'Het gemiddelde TTFT-budget is een rekenvoorbeeld. Voor stabiele prestaties'
    yield 'moet ook de traagste aanvraag binnen de grens blijven.'
    yield ''
    yield 'Snelheid bij 8K en 64 uitvoertokens, gegroepeerd naar vers verwerkte invoer'
    def short64():
        for suffix in ('','-repeat','-mix'):
            file=o/f'raw/q4-p31-chat{suffix}-sse-clean.jsonl'
            for r in map(json.loads,file.read_text().splitlines()):
                if r['depth']==8192 and r['limit']==64:yield r
    rows=list(short64())
    for n in sorted(set(r['timings']['prompt_n'] for r in rows)):
        speeds=[64/r['wall'] for r in rows if r['timings']['prompt_n']==n]
        yield f"{n} verse invoertokens    {sum(x>=50 for x in speeds)}/{len(speeds)} op doel    {fmt(min(speeds))} tot {fmt(max(speeds))} tokens/s"
    yield 'De groepen bevatten verschillende vragen. Dit is geen geïsoleerde vergelijking.'
    yield ''
    yield 'Precisie en werking'
    a=[data['audit'][k]['trace'] for k in ('p31','p31-mix')]+[data['boundaries']['q4-p31-chat-boundary']]
    yield f"Alle {count(sum(x['equal_rows'] for x in a))} rijen met samen {count(sum(x['scores'] for x in a))} FP32-scores waren bitgelijk aan llama.cpp."
    sides=[data['audit'][k]['side'] for k in ('p31','p31-mix')]+[a[-1]['side']]
    yield f"De afzonderlijke matvec-controle vergeleek {count(sum(x['mat_values'] for x in sides))} waarden met de native CUDA-berekening."
    audit=sides+[data['fine']['q4-p31-chat-fine']['side']]
    n=sum(x['restore_checks'] for x in audit)
    g=sum(x['reads'] for x in audit)
    yield f'Bij alle {n} herstelde tussenstanden, inclusief {g} GPU-treffers, was de teruggelezen'
    yield f'toestand bytegelijk aan de hostkopie ({count(n*52691548)} bytes gecontroleerd).'
    fine=data['fine']['q4-p31-chat-fine']
    yield f"De extra proef rond de acht grenzen gaf {count(fine['scores'])} bitgelijke scores."
    yield 'De extra proef herhaalt ook de opwarming. Deze scores staan los van de hoofdtelling.'
    if (o/'regression/extension.json').is_file():
        from extension31 import check
        check()
        yield 'De extra test vond in fase 30 een afwijking na het verlengen van een bewerkte prompt.'
        yield 'Op 9.216 tokens leverde fase 30 “iso” en standaard llama.cpp “.”.'
        yield 'Fase 31 behield het laatste checkpoint en gaf op alle 232 posities gelijke scores.'
    yield 'De scorecontrole omvat ook de opbouw van de context en de grensgevallen.'
    yield 'De teksten van fase 31 en llama.cpp waren gelijk. Dit geldt voor de geteste invoer.'
    api=json.loads((o/'checks/api-q4-p31.json').read_text())
    bad=[x for x in api['checks'] if x['code'] not in x['text']]
    for r in bad:
        yield f"Beide servers gaven bij de controlevraag over {r['code']} hetzelfde onjuiste antwoord “{r['text']}”."
    yield ''
    partial=sum(d.get('cuda',{}).get('skips',0)>0 for d in data['diagnostics'].values())
    if partial:
        yield f'In {partial} van de 6 tijdmetingen van fase 30 en 31 gebruikten enkele matrices de standaardkernel.'
        yield 'De VRAM-reserve bleef actief. Alle metingen tellen mee. Zie Metingen.txt per ronde.'
    yield 'Metingen.txt bevat ook de controles met 128 uitvoertokens en de checkpointkosten.'
    yield 'Methode.txt beschrijft de testgrenzen en wat wel en niet gemeten is.'
def detail():
    yield 'Fase 31    /    Deelmetingen'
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
    for k in ('stock','p30'):
        first,done=paired(k)
        yield f'Fase 31 tegen {k:>5}      {first:>2} keer eerder tekst     {done:>2} keer eerder klaar'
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
    yield 'Herstel van tussenstanden in fase 31, inclusief antwoorden van 128 tokens'
    yield 'Serie       Hersteld   Via GPU   Op GPU gezet   Captures   Punten   CPU-wachtacties'
    for name,suffix in [('eerste',''),('tweede','-repeat'),('mix','-mix'),('host','-host-mix')]:
        q=(data['host'] if name=='host' else data['diagnostics'][f'q4-p31-chat{suffix}-sse-clean'])['side']
        yield f"{name:<8} {q['loads']:>11} {q['reads']:>9} {q['writes']:>14} {q['batches']:>10} {q['snapshots']:>8} {q['waits']:>17}"
    yield 'Elke GPU-treffer vermijdt het opnieuw opsturen van 50,25 MiB toestand.'
    yield 'CPU-wachtacties tellen alleen het afronden van de afzonderlijke kopieerstroom.'
    yield ''
    yield 'Vergelijking binnen fase 31, telkens één meertalige ronde van dezelfde 16 vragen'
    yield 'Host houdt dezelfde acht punten aan zonder GPU-kopie voor hergebruik.'
    yield 'Pos.   Uit    Host t/s   GPU t/s    Verschil    TTFT host ms    TTFT GPU ms'
    for d in depths:
        for n in ('32','64'):
            a,b=data['host_rates'][d][n],data['mix']['p31'][d][n]
            x,y=a['http_tps'],b['http_tps']
            yield f"{label(d):>4} {n:>5} {fmt(x):>11} {fmt(y):>9} {change(y,x):>11} {fmt(a['median_ms'],1):>15} {fmt(b['median_ms'],1):>14}"
    gpu=data['diagnostics']['q4-p31-chat-mix-sse-clean']['side']
    def mixed(suffix):
        return list(map(json.loads,(o/f'raw/q4-p31-chat{suffix}-mix-sse-clean.jsonl').read_text().splitlines()))
    x,y=mixed('-host'),mixed('')
    hits=[]
    for a,b,event in zip(x,y,gpu['events'],strict=True):
        assert a['prompt_digest']==b['prompt_digest'] and a['limit']==b['limit']
        if event[3]:hits.append((a['deltas'][0]-b['deltas'][0])*1000)
    assert len(hits)==gpu['reads']
    def aggregate(rows):
        return sum(r['limit'] for r in rows)/sum(r['wall'] for r in rows)
    yield f'Alle 16 vragen samen     host {fmt(aggregate(x))} t/s    GPU {fmt(aggregate(y))} t/s'
    yield f'Bij {sum(v>0 for v in hits)} van de {len(hits)} GPU-treffers kwam de eerste tekst eerder.'
    yield f'Op deze treffers was het gemiddelde verschil {fmt(statistics.mean(hits),1)} ms ten gunste van de GPU.' if statistics.mean(hits)>=0 else f'Bij treffers kwam de eerste tekst gemiddeld {fmt(-statistics.mean(hits),1)} ms later met de GPU.'
    yield 'Een enkele ronde is gevoelig voor desktopgebruik en kloksnelheid.'
    yield ''
    yield 'Opbouw van de achtergrond, gemiddelde prompttijd op de server over drie rondes'
    yield 'Profiel     0–8K (s)   8–16K (s)   Laatste blok 8K (ms)   Laatste blok 16K (ms)'
    for k in profiles:
        fills=[data['diagnostics'][f'q4-{k}-chat{suffix}-sse-clean']['fill'] for suffix in ('','-repeat','-mix')]
        avg=lambda fn:statistics.mean(map(fn,fills))
        yield f"{k:<8} {fmt(avg(lambda x:sum(x[:8]))/1000):>11} {fmt(avg(lambda x:sum(x[8:]))/1000):>11} {fmt(avg(lambda x:x[7]),1):>22} {fmt(avg(lambda x:x[15]),1):>22}"
    yield 'De context groeit in stappen van 1.024 tokens. De tweede helft begint na de 8K-vragen.'
    yield 'Deze opbouw omvat de aanleg van de tussenstanden. Model laden en afkoelen vallen erbuiten.'
    yield ''
    yield 'Extra gewichtkopieën in VRAM voor de geoptimaliseerde kernels'
    yield 'Serie       Fase 30   Fase 31     Alle 33 lagen bleven steeds op de GPU.'
    for name,suffix in [('eerste',''),('tweede','-repeat'),('mix','-mix')]:
        a,b=[data['diagnostics'][f'q4-{k}-chat{suffix}-sse-clean']['cuda'] for k in ('p30','p31')]
        yield f"{name:<8} {173-a['skips']:>6}/173 {173-b['skips']:>5}/173"
        for name2,record in [('fase 30',a),('fase 31',b)]:
            if record['skips']:yield f"  {name2}    {count(2332231680-record['bytes'])} bytes minder gekopieerd"
    yield 'Bij minder dan 173 kopieën gebruiken de overige matrices de standaardkernel.'
    yield 'Aantal overgeslagen kopieën bij de afzonderlijke scorecontroles'
    for k in ('p30','p31'):
        checks=[data['audit'][k+x]['side'] for x in ('','-mix')]+[data['boundaries'][f'q4-{k}-chat-boundary']['side']]
        skipped=[int(z['packed']!=2332231680) for z in checks]
        yield f"{k}    eerste {skipped[0]}    mix {skipped[1]}    grens {skipped[2]}"
    yield 'Bij de tijdmetingen vergelijken we tekst en aantallen. De scorecontroles lopen apart.'
    yield ''
    yield 'Controle met gelijke aantallen gewichtkopieën per vergelijkingspaar'
    yield 'Alleen de rondes waarin fase 30 en fase 31 evenveel extra kopieën maakten.'
    yield 'Ook de byteomvang moet gelijk zijn. De hoofdtabel gebruikt alle rondes.'
    matched=[]
    for suffix in ('','-repeat','-mix'):
        tags=[f'q4-{k}-chat{suffix}-sse-clean' for k in ('p30','p31')]
        if len({data['diagnostics'][tag]['cuda']['bytes'] for tag in tags})==1:
            matched.extend(zip(*[map(json.loads,(o/f'raw/{tag}.jsonl').read_text().splitlines()) for tag in tags],strict=True))
    if not matched:yield 'Er waren geen rondes met gelijke aantallen kopieën.'
    yield 'Pos.   Uit  Paren   Fase 30   Fase 31    vs. 30   ≥50 in 31'
    for d in depths:
        for n in (32,64):
            pairs=[(a,b) for a,b in matched if a['limit']==n and str(a['depth'])==d]
            if not pairs:continue
            assert all((a['prompt_digest'],a['limit'])==(b['prompt_digest'],b['limit']) for a,b in pairs)
            x,y=[n*len(pairs)/sum(p[i]['wall'] for p in pairs) for i in range(2)]
            hits=sum(n/b['wall']>=50 for a,b in pairs)
            yield f"{label(d):>4} {n:>5} {len(pairs):>6} {fmt(x):>9} {fmt(y):>9} {change(y,x):>9} {hits:>8}/{len(pairs)}"
    yield ''
    yield 'Gemiddelde invoerkosten bij korte vragen, zes aanvragen per regel'
    yield 'Pos.   Uit   Nieuwe tokens 30 → 31   Prompt ms 30 → 31    Eerste tekst ms 30 → 31'
    for d in depths:
        for n in ('32','64'):
            a,b=[data['combined'][k][d][n] for k in ('p30','p31')]
            yield f"{label(d):>4} {n:>5} {fmt(statistics.mean(a['input_tokens']),1):>13} → {fmt(statistics.mean(b['input_tokens']),1):<6} {fmt(a['prompt_ms'],1):>8} → {fmt(b['prompt_ms'],1):<7} {fmt(a['mean_ms'],1):>13} → {fmt(b['mean_ms'],1):<6}"
    yield ''
    rows=list(csv.DictReader((o/'driver/sensors.csv').open()))
    runs=list(csv.DictReader((o/'driver/conditions.csv').open()))
    yield f"Tijdens de {len(runs)} afgeronde proeven was de hoogste temperatuur {max(int(x['temp_C']) for x in rows)} °C en bleef minstens {min(int(x['free_MiB']) for x in rows)} MiB VRAM vrij."
    yield f"De thermische vertragingsteller nam in totaal toe met {sum(int(x['thermal_us']) for x in runs)} microseconden."
for name,fn in [('Resultaten',summary),('Metingen',detail)]:
    (o/(name+'.txt')).write_text('\n'.join(fn())+'\n')
