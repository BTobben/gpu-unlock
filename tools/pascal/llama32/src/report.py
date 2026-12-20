"""Regenerate the Dutch tables and the short report from verified measurements."""
import os,json,csv,statistics
from pathlib import Path
o=Path(os.environ['O'])
data=json.loads((o/'summary.json').read_text())
profiles=['stock','p31','p32']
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
    yield 'Pos.   Uit  llama.cpp  Fase 31  Fase 32  vs. basis   vs. 31   ≥50 in 32'
    for d in depths:
        for n in (('32','64','128') if section=='profiles' else ('32','64')):
            a,c,z=[p[k][d][n]['http_tps'] for k in profiles]
            q=p['p32'][d][n]
            yield f"{label(d):>4} {n:>5} {fmt(a):>10} {fmt(c):>8} {fmt(z):>8} {change(z,a):>10} {change(z,c):>8} {q['http_above50']:>6}/{q['requests']}"
def ttft():
    yield 'Tijd tot de eerste zichtbare tekst bij korte antwoorden, mediaan in ms'
    yield 'Pos.  llama.cpp  Fase 31  Fase 32   vs. 31'
    for d in depths:
        a,c,z=[data['combined'][k][d]['short']['median_ms'] for k in profiles]
        yield f"{label(d):>4} {fmt(a,1):>10} {fmt(c,1):>8} {fmt(z,1):>8} {change(z,c):>8}"
def paired(k):
    def cases(profile):
        for suffix in ('','-repeat','-mix'):
            tag=f'q4-{profile}-chat{suffix}-sse-clean'
            for r in map(json.loads,(o/f'raw/{tag}.jsonl').read_text().splitlines()):
                if r['limit']<128:yield r
    pairs=list(zip(cases(k),cases('p32'),strict=True))
    assert len(pairs)==24
    assert all((a['prompt_digest'],a['limit'],a['text'])==(b['prompt_digest'],b['limit'],b['text']) for a,b in pairs)
    return sum(a['deltas'][0]>b['deltas'][0] for a,b in pairs),sum(a['wall']>b['wall'] for a,b in pairs)
def summary():
    yield 'Fase 32    /    Qwen3.5-4B Q4_0 op de GTX 1070    /    llama.cpp b13525'
    yield '='*86
    yield ''
    short=[data['combined']['p32'][d][n] for d in depths for n in ('32','64')]
    hits=sum(x['http_above50'] for x in short)
    total=sum(x['requests'] for x in short)
    yield f'{hits} van {total} korte aanvragen haalden 50 tokens/s over de volledige lokale API-aanvraag.'
    baseline,previous=[sum(data['combined'][k][d][n]['http_above50'] for d in depths for n in ('32','64')) for k in ('stock','p31')]
    yield f'Fase 31 haalde de grens bij {previous} van de {total} aanvragen en standaard llama.cpp bij {baseline}.'
    yield 'De lange achtergrond was al ingelezen. Stabiel vereist hier minstens 50 bij elke aanvraag.'
    yield 'De tabel geeft het totale aantal uitvoertokens gedeeld door de totale clienttijd.'
    yield 'De percentages vergelijken fase 32 met de twee opnieuw gemeten referenties.'
    yield ''
    yield from rates('combined')
    yield ''
    yield 'Controle met langere antwoorden, zelfde eenheid en kolomvolgorde'
    for line in rates('profiles'):
        if '128' in line.split()[:2]:yield line
    yield ''
    yield from ttft()
    yield ''
    first,done=paired('p31')
    yield f'Bij {first} van de 24 korte aanvragen leverde fase 32 eerder tekst dan fase 31.'
    yield f'Bij {done} van de 24 was de hele stream eerder klaar.'
    yield ''
    yield 'Waar gaat de tijd naartoe? Gemiddelde per aanvraag in fase 32'
    yield 'Pos.   Uit    TTFT ms    Rest ms    Totaal ms    Budget ms    Decode tokens/s'
    for d in depths:
        for n in ('32','64'):
            q=data['combined']['p32'][d][n]
            yield f"{label(d):>4} {n:>5} {fmt(q['mean_ms'],1):>10} {fmt(q['wall_ms']-q['mean_ms'],1):>10} {fmt(q['wall_ms'],1):>12} {int(n)*20:>12} {fmt(q['tps']):>18}"
    yield ''
    yield 'De rest duurt van de eerste tekst tot het einde van de stream. De laatste kolom'
    yield 'gebruikt de servertijd voor de uitvoertokens na het eerste. TTFT is inclusief HTTP.'
    yield ''
    yield 'Hoeveel tijd kan er naar de eerste tekst gaan bij dezelfde resterende streamtijd?'
    yield 'Pos.   Uit  TTFT-budget ms   Gemeten ms   Grootste overschrijding hele aanvraag ms'
    for d in depths:
        for n in ('32','64'):
            q=data['combined']['p32'][d][n]
            budget=int(n)*20-(q['wall_ms']-q['mean_ms'])
            over=max(0,1000*int(n)/min(q['http_rates'])-int(n)*20)
            yield f"{label(d):>4} {n:>5} {fmt(budget,1):>15} {fmt(q['mean_ms'],1):>12} {fmt(over,1):>40}"
    yield 'Het gemiddelde TTFT-budget is een rekenvoorbeeld. Voor stabiele prestaties'
    yield 'moet ook de traagste aanvraag binnen de grens blijven.'
    yield ''
    yield 'Generatie na het eerste token, alle antwoordlengtes samen'
    yield 'Pos.  Profiel    Tokens/s   Laagste    ≥50     Ms per token'
    for d in depths:
        for k in profiles:
            cases=[data['combined'][k][d][n] for n in ('32','64','128')]
            new=sum(c['tokens']-c['requests'] for c in cases)
            elapsed=sum(c['requests']*c['predicted_ms'] for c in cases)
            q=[x for c in cases for x in c['rates']]
            assert len(q)==18
            yield f"{label(d):>4} {k:>8} {fmt(new*1000/elapsed):>11} {fmt(min(q)):>9} {sum(x>=50 for x in q):>5}/18 {fmt(elapsed/new,3):>14}"
    yield ''
    yield 'Generatie na het eerste token, zes aanvragen per cel'
    yield 'Pos.   Uit  llama.cpp  Fase 31  Fase 32  vs. 31   Min. fase 32    ≥50 in 32'
    for d in depths:
        for n in ('32','64','128'):
            a,b,c=[data['combined'][k][d][n] for k in profiles]
            yield f"{label(d):>4} {n:>5} {fmt(a['tps']):>10} {fmt(b['tps']):>8} {fmt(c['tps']):>8} {change(c['tps'],b['tps']):>8} {fmt(min(c['rates'])):>11} {c['above50']:>9}/6"
    yield ''
    yield 'Integriteit'
    checks=[data['audit']['p32'+s]['trace'] for s in ('','-mix')]
    checks+=[data[k]['q4-p32-chat-'+z] for k,z in [('boundaries','boundary'),('fine','fine')]]
    yield f"Alle {count(sum(x['scores'] for x in checks))} FP32-scores waren bit voor bit gelijk aan llama.cpp"
    yield f"en fase 31 in de {count(sum(x['equal_rows'] for x in checks))} gecontroleerde posities, inclusief opwarming en contextopbouw."
    yield 'In de aparte snelheidsmetingen waren ook de antwoorden en tokenaantallen gelijk.'
    api=json.loads((o/'checks/api-q4-p32.json').read_text())
    yield 'Extra API-proef, gevraagde code en antwoord voor zowel llama.cpp als fase 32'
    for r in api['checks']:yield f"  {r['code']}    {r['text']!r}"
    yield 'Overeenkomst met de referentie geeft geen garantie dat een antwoord inhoudelijk juist is.'
    yield ''
    dec=[row for setname in ('audit','boundaries','fine') for k,v in data[setname].items()
         if 'p32' in k for row in v['side']['decode']]
    total=sum(r[3] for r in dec)
    yield f"Extra directe vergelijking van {total} attentionresultaten met {count(total*4096)} FP32-waarden."
    yield ''
    yield from micro()

def micro():
    q=data['micro']
    yield 'Losse CUDA-proeven bij één uitvoertoken, mediaan van de tijd per aanroep'
    yield 'Attention   KV-posities    llama.cpp µs   Fase 32 µs    Verschil    GB/s basis    GB/s fase 32'
    for d in ('8448','16640'):
        r=q[d]
        a,b=r['reference_us'],r['selected_us']
        yield f"{label(str(int(d)-256)):>9} {d:>13} {fmt(a,3):>15} {fmt(b,3):>12} {change(b,a):>11} {fmt(r['ref_gb_s'],1):>13} {fmt(r['gb_s'],1):>15}"
    yield 'De teller is de omvang van K en V samen, inclusief de opvulling. Fase 31'
    yield 'gebruikt bij deze vorm dezelfde CUDA-functie als standaard llama.cpp.'
    yield 'Alleen varianten met identieke FP32-uitvoer kwamen in aanmerking.'
    yield ''
    yield 'Q6_K-uitvoerlaag    Tijd µs       GB/s     Sneller dan fase 31 in dezelfde ronde'
    for k,n in [('native','llama.cpp'),('p31','Fase 31'),('32-2-true','Fase 32')]:
        r=q['head'][k]
        wins=str(r['faster'])+'/23' if k!='p31' else '—'
        yield f"{n:<17} {fmt(r['median_us']):>9} {fmt(r['gb_s'],1):>10} {wins:>16}"
    yield 'De teller is hier 521.472.000 bytes aan gewichten voor 248.320 scores.'
    yield 'Beide tabellen tonen berekende effectieve bandbreedte, zonder DRAM-tellers.'
    yield 'De microproeven dienen voor de keuze van de kernels. De API-reeksen meten'
    yield 'afzonderlijk het effect van beide veranderingen op het volledige model.'

def detail():
    yield 'Fase 32    /    Deelmetingen'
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
    for k in ('stock','p31'):
        first,done=paired(k)
        yield f'Fase 32 tegen {k:>5}      {first:>2} keer eerder tekst     {done:>2} keer eerder klaar'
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
    yield 'Controle van de GPU-uitvoering in de snelheidsmetingen'
    yield 'Profiel en reeks                       Min. vrij MiB   Zonder extra gewichtsindeling   Grafiekherhalingen'
    for tag,q in data['diagnostics'].items():
        if 'cuda' not in q:continue
        yield f"{tag:<38} {q['free']:>13} {q['cuda']['skips']:>29} {q['graphs']['replays']:>21}"
    yield ''
    rows=list(csv.DictReader((o/'driver/sensors.csv').open()))
    runs=list(csv.DictReader((o/'driver/conditions.csv').open()))
    yield f"Tijdens de {len(runs)} afgeronde proeven was de hoogste temperatuur {max(int(x['temp_C']) for x in rows)} °C en bleef minstens {min(int(x['free_MiB']) for x in rows)} MiB VRAM vrij."
    yield f"De thermische vertragingsteller nam in totaal toe met {sum(int(x['thermal_us']) for x in runs)} microseconden."
for name,fn in [('Resultaten',summary),('Metingen',detail)]:
    (o/(name+'.txt')).write_text('\n'.join(fn())+'\n')
