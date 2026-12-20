"""Regenerate the Dutch tables and the short report from verified measurements."""
import os,json,csv,statistics
from pathlib import Path
o=Path(os.environ['O'])
data=json.loads((o/'summary.json').read_text())
profiles=['stock','p29','p30']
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
    yield 'Pos.   Uit  llama.cpp  Fase 29  Fase 30  vs. basis   vs. 29   ≥50 in 30'
    for d in depths:
        for n in (('32','64','128') if section=='profiles' else ('32','64')):
            a,c,z=[p[k][d][n]['http_tps'] for k in profiles]
            q=p['p30'][d][n]
            yield f"{label(d):>4} {n:>5} {fmt(a):>10} {fmt(c):>8} {fmt(z):>8} {change(z,a):>10} {change(z,c):>8} {q['http_above50']:>6}/{q['requests']}"
def ttft():
    yield 'Tijd tot de eerste zichtbare tekst bij korte antwoorden, mediaan in ms'
    yield 'Pos.  llama.cpp  Fase 29  Fase 30   vs. 29'
    for d in depths:
        a,c,z=[data['combined'][k][d]['short']['median_ms'] for k in profiles]
        yield f"{label(d):>4} {fmt(a,1):>10} {fmt(c,1):>8} {fmt(z,1):>8} {change(z,c):>8}"
def paired(k):
    def cases(profile):
        for suffix in ('','-repeat','-mix'):
            tag=f'q4-{profile}-chat{suffix}-sse-clean'
            for r in map(json.loads,(o/f'raw/{tag}.jsonl').read_text().splitlines()):
                if r['limit']<128:yield r
    pairs=list(zip(cases(k),cases('p30'),strict=True))
    assert len(pairs)==24
    assert all((a['prompt_digest'],a['limit'],a['text'])==(b['prompt_digest'],b['limit'],b['text']) for a,b in pairs)
    return sum(a['deltas'][0]>b['deltas'][0] for a,b in pairs),sum(a['wall']>b['wall'] for a,b in pairs)
def summary():
    yield 'Fase 30    /    Qwen3.5-4B Q4_0 op de GTX 1070    /    llama.cpp b13525'
    yield '='*86
    yield ''
    short=[data['combined']['p30'][d][n] for d in depths for n in ('32','64')]
    hits=sum(x['http_above50'] for x in short)
    total=sum(x['requests'] for x in short)
    yield f'{hits} van {total} korte aanvragen haalden 50 tokens/s over de volledige lokale API-aanvraag.'
    baseline,previous=[sum(data['combined'][k][d][n]['http_above50'] for d in depths for n in ('32','64')) for k in ('stock','p29')]
    yield f'Fase 29 haalde de grens bij {previous} van de {total} aanvragen en standaard llama.cpp bij {baseline}.'
    yield 'De lange achtergrond was al ingelezen. Stabiel vereist hier minstens 50 bij elke aanvraag.'
    yield 'De tabel geeft het totale aantal uitvoertokens gedeeld door de totale clienttijd.'
    yield 'De percentages vergelijken fase 30 met de twee opnieuw gemeten referenties.'
    yield ''
    yield from rates('combined')
    yield ''
    yield 'Controle met langere antwoorden, zelfde eenheid en kolomvolgorde'
    for line in rates('profiles'):
        if '128' in line.split()[:2]:yield line
    yield ''
    yield from ttft()
    yield ''
    first,done=paired('p29')
    yield f'Bij {first} van de 24 korte aanvragen leverde fase 30 eerder tekst dan fase 29.'
    yield f'Bij {done} van de 24 was de hele stream eerder klaar.'
    yield ''
    yield 'Waar gaat de tijd naartoe? Gemiddelde per aanvraag in fase 30'
    yield 'Pos.   Uit    TTFT ms    Rest ms    Totaal ms    Budget ms    Decode tokens/s'
    for d in depths:
        for n in ('32','64'):
            q=data['combined']['p30'][d][n]
            yield f"{label(d):>4} {n:>5} {fmt(q['mean_ms'],1):>10} {fmt(q['wall_ms']-q['mean_ms'],1):>10} {fmt(q['wall_ms'],1):>12} {int(n)*20:>12} {fmt(q['tps']):>18}"
    yield ''
    yield 'De rest duurt van de eerste tekst tot het einde van de stream. De laatste kolom'
    yield 'gebruikt de servertijd voor de uitvoertokens na het eerste. TTFT is inclusief HTTP.'
    yield ''
    yield 'Hoeveel tijd kan er naar de eerste tekst gaan bij dezelfde resterende streamtijd?'
    yield 'Pos.   Uit  TTFT-budget ms   Gemeten ms   Grootste overschrijding hele aanvraag ms'
    for d in depths:
        for n in ('32','64'):
            q=data['combined']['p30'][d][n]
            budget=int(n)*20-(q['wall_ms']-q['mean_ms'])
            over=max(0,1000*int(n)/min(q['http_rates'])-int(n)*20)
            yield f"{label(d):>4} {n:>5} {fmt(budget,1):>15} {fmt(q['mean_ms'],1):>12} {fmt(over,1):>40}"
    yield 'Het gemiddelde TTFT-budget is een rekenvoorbeeld. Voor stabiele prestaties'
    yield 'moet ook de traagste aanvraag binnen de grens blijven.'
    yield ''
    yield 'Snelheid bij 8K en 64 uitvoertokens, gegroepeerd naar vers verwerkte invoer'
    def short64():
        for suffix in ('','-repeat','-mix'):
            file=o/f'raw/q4-p30-chat{suffix}-sse-clean.jsonl'
            for r in map(json.loads,file.read_text().splitlines()):
                if r['depth']==8192 and r['limit']==64:yield r
    rows=list(short64())
    for n in sorted(set(r['timings']['prompt_n'] for r in rows)):
        speeds=[64/r['wall'] for r in rows if r['timings']['prompt_n']==n]
        yield f"{n} verse invoertokens    {sum(x>=50 for x in speeds)}/{len(speeds)} op doel    {fmt(min(speeds))} tot {fmt(max(speeds))} tokens/s"
    yield 'De groepen bevatten verschillende vragen. Dit is geen geïsoleerde vergelijking.'
    yield ''
    yield 'Precisie en werking'
    a=[data['audit'][k]['trace'] for k in ('p30','p30-mix')]+[data['boundaries']['q4-p30-chat-boundary']]
    yield f"Alle {count(sum(x['equal_rows'] for x in a))} rijen met samen {count(sum(x['scores'] for x in a))} FP32-scores waren bitgelijk aan llama.cpp."
    sides=[data['audit'][k]['side'] for k in ('p30','p30-mix')]+[a[-1]['side']]
    yield f"De afzonderlijke matvec-controle vergeleek {count(sum(x['mat_values'] for x in sides))} waarden met de native CUDA-berekening."
    states=[x for group in data['states'].values() for x in group]
    yield f"Alle {len(states)} opgeslagen tussenstanden waren bytegelijk aan fase 29 ({count(sum(x['bytes'] for x in states))} bytes)."
    yield 'De scorecontrole omvat ook de opbouw van de context en de grensgevallen.'
    yield 'De geteste teksten bleven gelijk. Dit bewijst geen gelijkheid voor alle invoer.'
    api=json.loads((o/'checks/api-q4-p30.json').read_text())
    bad=[x for x in api['checks'] if x['code'] not in x['text']]
    for r in bad:
        yield f"Beide servers gaven bij de controlevraag over {r['code']} hetzelfde onjuiste antwoord “{r['text']}”."
    yield ''
    partial=sum(d.get('cuda',{}).get('skips',0)>0 for d in data['diagnostics'].values())
    if partial:
        yield f'In {partial} van de 6 tijdmetingen van fase 29 en 30 gebruikte één matrix de standaardkernel.'
        yield 'De VRAM-reserve bleef actief. Alle metingen tellen mee. Zie Metingen.txt per ronde.'
    if (o/'control/checks/states-mix.json').exists():
        import verify_control30
        yield 'Een extra proef zonder één kopie gaf 198.656.000 bitgelijke scores en vier gelijke'
        yield 'tussenstanden. De gekozen matrix had dezelfde omvang als in de tijdmetingen.'
    yield 'Metingen.txt bevat ook de controles met 128 uitvoertokens en de checkpointkosten.'
    yield 'Methode.txt beschrijft de testgrenzen en wat wel en niet gemeten is.'
def detail():
    yield 'Fase 30    /    Deelmetingen'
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
    for k in ('stock','p29'):
        first,done=paired(k)
        yield f'Fase 30 tegen {k:>5}      {first:>2} keer eerder tekst     {done:>2} keer eerder klaar'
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
    yield 'Promptverwerking en synchronisatie tijdens de tijdmetingen'
    yield 'Per regel zijn beide versies over dezelfde vragen gemeten, inclusief de 128-tokencontroles.'
    yield 'Serie     Aanvragen   Promptbatches 29 → 30   GPU-kopieën   CPU-wachtacties bij afronding'
    for name,suffix in [('eerste',''),('tweede','-repeat'),('mix','-mix')]:
        a,b=[data['diagnostics'][f'q4-{k}-chat{suffix}-sse-clean']['side'] for k in ('p29','p30')]
        assert a['plans']==b['plans'] and a['saved']==b['saved']
        yield f"{name:<8} {len(a['plans']):>10} {a['tiles']//8:>14} → {b['tiles']//8:<6} {48*b['snapshots']:>12} {b['waits']:>17}"
    yield 'De laatste batch van vier tokens per aanvraag valt buiten deze telling.'
    yield 'De CPU controleert eenmaal per tussenstand of de kopieën klaar zijn.'
    yield 'De wachtteller telt expliciete synchronisaties op de aparte kopieerstroom.'
    yield 'Andere wachttijden, zoals het ophalen van logits, blijven in de API-tijd.'
    yield ''
    yield 'Extra gewichtkopieën in VRAM voor de geoptimaliseerde kernels'
    yield 'Serie       Fase 29   Fase 30     Alle 33 lagen bleven steeds op de GPU.'
    for name,suffix in [('eerste',''),('tweede','-repeat'),('mix','-mix')]:
        a,b=[data['diagnostics'][f'q4-{k}-chat{suffix}-sse-clean']['cuda'] for k in ('p29','p30')]
        yield f"{name:<8} {173-a['skips']:>6}/173 {173-b['skips']:>5}/173"
    yield 'Bij 172 kopieën gebruikte één matrix de gewone CUDA-kernel van llama.cpp.'
    yield 'In de hoofdreeks gebruikten alle precisieruns van fase 29 en 30 de volledige set.'
    yield ''
    yield 'Controle met gelijke aantallen gewichtkopieën per vergelijkingspaar'
    yield 'Alleen de rondes waarin fase 29 en fase 30 evenveel extra kopieën maakten.'
    yield 'Het log bevat geen matrixnamen. De hoofdtabel gebruikt alle rondes.'
    matched=[]
    for suffix in ('','-repeat','-mix'):
        tags=[f'q4-{k}-chat{suffix}-sse-clean' for k in ('p29','p30')]
        if len({data['diagnostics'][tag]['cuda']['skips'] for tag in tags})==1:
            matched.extend(zip(*[map(json.loads,(o/f'raw/{tag}.jsonl').read_text().splitlines()) for tag in tags],strict=True))
    yield 'Pos.   Uit  Paren   Fase 29   Fase 30    vs. 29   ≥50 in 30'
    for d in depths:
        for n in (32,64):
            pairs=[(a,b) for a,b in matched if a['limit']==n and str(a['depth'])==d]
            if not pairs:continue
            assert all((a['prompt_digest'],a['limit'])==(b['prompt_digest'],b['limit']) for a,b in pairs)
            x,y=[n*len(pairs)/sum(p[i]['wall'] for p in pairs) for i in range(2)]
            hits=sum(n/b['wall']>=50 for a,b in pairs)
            yield f"{label(d):>4} {n:>5} {len(pairs):>6} {fmt(x):>9} {fmt(y):>9} {change(y,x):>9} {hits:>8}/{len(pairs)}"
    yield ''
    yield 'Verschillen bij korte antwoorden, gegroepeerd naar vers verwerkte invoer'
    yield 'Pos.  Vers  Aantal  Prompt ms 29 → 30    TTFT ms 29 → 30   API-tijd ms 29 → 30'
    def by_prompt(k,d,fresh):
        q=[]
        for suffix in ('','-repeat','-mix'):
            p=o/f'raw/q4-{k}-chat{suffix}-sse-clean.jsonl'
            q.extend(r for r in map(json.loads,p.read_text().splitlines()) if r['limit']<128 and str(r['depth'])==d and r['timings']['prompt_n']==fresh)
        return q
    for d in depths:
        for fresh in (128,96,64):
            a,b=[by_prompt(k,d,fresh) for k in ('p29','p30')]
            assert [r['prompt_digest'] for r in a]==[r['prompt_digest'] for r in b]
            if not a:continue
            def values(q):
                return [statistics.mean(fn(r) for r in q) for fn in (lambda r:r['timings']['prompt_ms'],lambda r:r['deltas'][0]*1000,lambda r:r['wall']*1000)]
            parts=[f"{fmt(x,1):>8} → {fmt(y,1):<7}" for x,y in zip(values(a),values(b))]
            yield f"{label(d):>4} {fresh:>5} {len(a):>6} "+' '.join(parts)
    yield 'De getallen per groep zijn gemiddelden. De groepen bevatten verschillende vragen en lengtes.'
    yield ''
    rows=list(csv.DictReader((o/'driver/sensors.csv').open()))
    runs=list(csv.DictReader((o/'driver/conditions.csv').open()))
    yield f"Tijdens de {len(runs)} afgeronde proeven was de hoogste temperatuur {max(int(x['temp_C']) for x in rows)} °C en bleef minstens {min(int(x['free_MiB']) for x in rows)} MiB VRAM vrij."
    yield f"De thermische vertragingsteller nam in totaal toe met {sum(int(x['thermal_us']) for x in runs)} microseconden."
for name,fn in [('Resultaten',summary),('Metingen',detail)]:
    (o/(name+'.txt')).write_text('\n'.join(fn())+'\n')
