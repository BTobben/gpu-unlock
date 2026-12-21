"""Regenerate the Dutch tables and the short report from verified measurements."""
import os,json,csv,statistics
from pathlib import Path
o=Path(os.environ['O'])
data=json.loads((o/'summary.json').read_text())
profiles=['stock','p32','p33']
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
    yield 'Pos.   Uit  llama.cpp  Fase 32  Fase 33  vs. basis   vs. 32   ≥50 in 33'
    for d in depths:
        for n in (('32','64','128') if section=='profiles' else ('32','64')):
            a,c,z=[p[k][d][n]['http_tps'] for k in profiles]
            q=p['p33'][d][n]
            yield f"{label(d):>4} {n:>5} {fmt(a):>10} {fmt(c):>8} {fmt(z):>8} {change(z,a):>10} {change(z,c):>8} {q['http_above50']:>6}/{q['requests']}"
def ttft():
    yield 'Tijd tot de eerste zichtbare tekst bij korte antwoorden, mediaan in ms'
    yield 'Pos.  llama.cpp  Fase 32  Fase 33   vs. 32'
    for d in depths:
        a,c,z=[data['combined'][k][d]['short']['median_ms'] for k in profiles]
        yield f"{label(d):>4} {fmt(a,1):>10} {fmt(c,1):>8} {fmt(z,1):>8} {change(z,c):>8}"
def paired(k):
    def cases(profile):
        for suffix in ('','-repeat','-mix'):
            tag=f'q4-{profile}-chat{suffix}-sse-clean'
            for r in map(json.loads,(o/f'raw/{tag}.jsonl').read_text().splitlines()):
                if r['limit']<128:yield r
    pairs=list(zip(cases(k),cases('p33'),strict=True))
    assert len(pairs)==24
    assert all((a['prompt_digest'],a['limit'],a['text'])==(b['prompt_digest'],b['limit'],b['text']) for a,b in pairs)
    return sum(a['deltas'][0]>b['deltas'][0] for a,b in pairs),sum(a['wall']>b['wall'] for a,b in pairs)
def summary():
    yield 'Fase 33    /    Qwen3.5-4B Q4_0 op de GTX 1070    /    llama.cpp b13525'
    yield '='*86
    yield ''
    short=[data['combined']['p33'][d][n] for d in depths for n in ('32','64')]
    hits=sum(x['http_above50'] for x in short)
    total=sum(x['requests'] for x in short)
    yield f'{hits} van {total} korte aanvragen haalden 50 tokens/s over de volledige lokale API-aanvraag.'
    baseline,previous=[sum(data['combined'][k][d][n]['http_above50'] for d in depths for n in ('32','64')) for k in ('stock','p32')]
    yield f'Fase 32 haalde de grens bij {previous} van de {total} aanvragen en standaard llama.cpp bij {baseline}.'
    yield 'De lange achtergrond was al ingelezen. Stabiel vereist hier minstens 50 bij elke aanvraag.'
    yield 'De tabel geeft het totale aantal uitvoertokens gedeeld door de totale clienttijd.'
    yield 'De percentages vergelijken fase 33 met de twee opnieuw gemeten referenties.'
    yield ''
    yield from rates('combined')
    yield ''
    yield 'Alle 24 korte aanvragen samen, beide contextlengtes even vaak'
    yield 'Profiel   API t/s  TTFT gemiddeld ms   Nieuwe invoertokens   Prompt ms    ≥50'
    agg={}
    for k in profiles:
        z=[data['combined'][k][d][n] for d in depths for n in ('32','64')]
        assert all(q['requests']==6 for q in z)
        agg[k]=sum(q['tokens'] for q in z)*1000/sum(q['requests']*q['wall_ms'] for q in z)
        avg=lambda field: statistics.mean(q[field] for q in z)
        fresh=statistics.mean(v for q in z for v in q['input_tokens'])
        yield f"{k:<8} {fmt(agg[k]):>8} {fmt(avg('mean_ms'),1):>18} {fmt(fresh,2):>20} {fmt(avg('prompt_ms'),2):>11} {sum(q['http_above50'] for q in z):>5}/24"
    yield f"Fase 33 tegenover fase 32 {change(agg['p33'],agg['p32'])} en tegenover llama.cpp {change(agg['p33'],agg['stock'])}."
    yield ''
    yield 'Controle met langere antwoorden, zelfde eenheid en kolomvolgorde'
    for line in rates('profiles'):
        if '128' in line.split()[:2]:yield line
    yield ''
    yield from ttft()
    yield ''
    first,done=paired('p32')
    yield f'Bij {first} van de 24 korte aanvragen leverde fase 33 eerder tekst dan fase 32.'
    yield f'Bij {done} van de 24 was de hele stream eerder klaar.'
    yield ''
    yield 'Waar gaat de tijd naartoe? Gemiddelde per aanvraag in fase 33'
    yield 'Pos.   Uit    TTFT ms    Rest ms    Totaal ms    Budget ms    Decode tokens/s'
    for d in depths:
        for n in ('32','64'):
            q=data['combined']['p33'][d][n]
            yield f"{label(d):>4} {n:>5} {fmt(q['mean_ms'],1):>10} {fmt(q['wall_ms']-q['mean_ms'],1):>10} {fmt(q['wall_ms'],1):>12} {int(n)*20:>12} {fmt(q['tps']):>18}"
    yield ''
    yield 'De rest duurt van de eerste tekst tot het einde van de stream. De laatste kolom'
    yield 'gebruikt de servertijd voor de uitvoertokens na het eerste. TTFT is inclusief HTTP.'
    yield ''
    yield 'Hoeveel tijd kan er naar de eerste tekst gaan bij dezelfde resterende streamtijd?'
    yield 'Pos.   Uit  TTFT-budget ms   Gemeten ms   Grootste overschrijding hele aanvraag ms'
    for d in depths:
        for n in ('32','64'):
            q=data['combined']['p33'][d][n]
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
    yield 'Pos.   Uit  llama.cpp  Fase 32  Fase 33  vs. 32   Min. fase 33    ≥50 in 33'
    for d in depths:
        for n in ('32','64','128'):
            a,b,c=[data['combined'][k][d][n] for k in profiles]
            yield f"{label(d):>4} {n:>5} {fmt(a['tps']):>10} {fmt(b['tps']):>8} {fmt(c['tps']):>8} {change(c['tps'],b['tps']):>8} {fmt(min(c['rates'])):>11} {c['above50']:>9}/6"
    yield ''
    yield 'Integriteit'
    checks=[data['audit']['p33'+s]['trace'] for s in ('','-mix')]
    checks+=[data[k]['q4-p33-chat-'+z] for k,z in [('boundaries','boundary'),('fine','fine')]]
    yield f"Alle {count(sum(x['scores'] for x in checks))} FP32-scores waren bit voor bit gelijk aan llama.cpp"
    yield f"en fase 32 in de {count(sum(x['equal_rows'] for x in checks))} gecontroleerde posities, inclusief opwarming en contextopbouw."
    yield 'In de aparte snelheidsmetingen waren ook de antwoorden en tokenaantallen gelijk.'
    api=json.loads((o/'checks/api-q4-p33.json').read_text())
    yield 'Extra API-proef, gevraagde code en antwoord voor zowel llama.cpp als fase 33'
    for r in api['checks']:yield f"  {r['code']}    {r['text']!r}"
    yield 'Overeenkomst met de referentie geeft geen garantie dat een antwoord inhoudelijk juist is.'
    yield ''
    dec=[row for setname in ('audit','boundaries','fine') for k,v in data[setname].items()
         if 'p33' in k for row in v['side']['decode']]
    total=sum(r[3] for r in dec)
    yield f"Extra directe vergelijking van {total} attentionresultaten met {count(total*4096)} FP32-waarden."
    yield ''
    yield 'Welke stap kost tijd?'
    yield 'De server telt bij het vullen van de context ook het aanleggen van tussenstanden mee.'
    yield 'De hergebruikte tekst is identiek. De kolom Vers geeft het gemiddelde aantal opnieuw berekende tokens.'
    yield 'Pos.  Profiel    Vers kort   Prompt kort ms    Opbouw 8 stappen s    Laatste stap ms'
    for d in depths:
        for k in profiles:
            cases=[data['combined'][k][d][n] for n in ('32','64')]
            fresh=statistics.mean(v for r in cases for v in r['input_tokens'])
            prompt=statistics.mean(r['prompt_ms'] for r in cases)
            i=0 if d=='8192' else 8
            blocks=[v['fill'][i:i+8] for t,v in data['diagnostics'].items() if t.startswith('q4-'+k+'-')]
            yield f"{label(d):>4} {k:>8} {fmt(fresh,1):>12} {fmt(prompt,1):>16} {fmt(statistics.median(sum(b) for b in blocks)/1000,3):>21} {fmt(statistics.median(b[-1] for b in blocks),1):>18}"
    yield 'Bij 16K omvat de opbouw alleen de uitbreiding vanaf 8K.'
    yield ''
    yield 'Tellers in de meertalige tijdproef, inclusief opbouw en opwarming'
    yield 'Profiel     Fusies SiLU   Waarvan 128    Q/K voorbereid   Min. vrij MiB'
    for k in ('p32','p33','p33-nopack'):
        z=data['control'] if k=='p33-nopack' else data['diagnostics']['q4-'+k+'-chat-mix-sse-clean']
        f=z['fusion']
        yield f"{k:<12} {f['done']:>11} {f.get('full',0):>13} {f.get('prepared',0):>18} {z['free']:>14}"
    yield 'Tellers beschrijven de inzet van een bewerking. Ze meten geen tijdwinst.'
    yield ''
    yield 'Controle met dezelfde twaalf tussenstanden, overige optimalisaties ongewijzigd'
    yield 'Eén meertalige ronde per instelling. De controle staat buiten alle hoofdgemiddelden.'
    yield 'Pos.  Uit  TTFT zonder / met gedeelde Q en K (ms)    API zonder / met (t/s)'
    for d in depths:
        for n in ('32','64'):
            a,b=data['control_rates'][d][n],data['mix']['p33'][d][n]
            yield f"{label(d):>4} {n:>4} {fmt(a['median_ms'],1):>16} / {fmt(b['median_ms'],1):<16} {fmt(a['http_tps']):>13} / {fmt(b['http_tps'])}"
    yield 'De timing van één controle is gevoelig voor klok, koeling en desktopactiviteit.'
    yield 'Modellen.txt bevat de afzonderlijke vergelijking op twaalf varianten.'

def models():
    yield 'Brede proef op de GTX 1070   /   Streaming via de lokale chat-API'
    yield ''
    yield 'Dezelfde vraag en invoerlengte per profiel, twee metingen per antwoordlimiet en diepte.'
    yield 'Basis is standaard llama.cpp. Test is het overdraagbare profiel portable.'
    yield 'Dit profiel gebruikt alleen de sampleroptimalisatie en bij Qwen ook de tekstcache'
    yield 'en de ondersteunde recurrente berekening. Er zijn geen 4B-specifieke matrixkopieën.'
    yield 'De hoofdproef met het volledige profiel p33 staat in Resultaten.txt.'
    yield ''
    yield 'Invoer en uitvoer worden per model getokeniseerd. De vragen verschillen van de hoofdproef.'
    yield 'Iedere snelheid telt werkelijke uitvoertokens gedeeld door de volledige aanvraagduur.'
    yield 'TTFT is de mediaan over vier aanvragen, in ms. ≥50 telt alle vier aanvragen van portable.'
    yield 'Code geeft aan of 6714 als los getal in de aparte opzoekproef voorkomt. Zie Antwoorden.txt.'
    yield ''
    yield '                                    TTFT (ms)        32 tokens       64 tokens     ≥50   Code'
    yield 'Model                      Pos.    Basis    Test    Basis   Test    Basis   Test'
    for k,row in data['wide'].items():
        for d in depths:
            q=row[d]
            a,b=q['stock'],q['portable']
            yield f"{names[k]:<26} {label(d):>4} {fmt(a['ttft'],1):>8} {fmt(b['ttft'],1):>7} {fmt(a['short']):>8} {fmt(b['short']):>6} {fmt(a['medium']):>8} {fmt(b['medium']):>6} {b['hit']:>4}/4   {'ja' if q['found'] else 'nee'}"
    yield ''
    yield 'Alle vier aanvragen per diepte samen. De percentages vergelijken portable met stock.'
    yield 'Model                      Pos.  Basis t/s   Test t/s   API t/s   TTFT ms    ≥50 basis   ≥50 test'
    for k,r in data['wide'].items():
        for d in depths:
            a,b=r[d]['stock'],r[d]['portable']
            yield f"{names[k]:<26} {label(d):>4} {fmt(a['all']):>10} {fmt(b['all']):>10} {change(b['all'],a['all']):>9} {change(b['ttft'],a['ttft']):>9} {a['hit']:>9}/4 {b['hit']:>8}/4"
    yield 'Een negatief percentage bij TTFT betekent dat de eerste tekst eerder verscheen.'
    yield ''
    checks=[row[d] for row in data['wide'].values() for d in depths]
    total=sum(row['info']['scores'] for row in data['wide'].values())
    yield f"{count(total)} vergeleken FP32-scores in de brede proef waren bit voor bit gelijk."
    yield f"Het getal 6714 kwam voor in {sum(s['found'] for s in checks)} van de {len(checks)} opzoekantwoorden."
    yield f"Er waren {sum(s['exact'] for s in checks)} antwoorden met uitsluitend de gevraagde vier cijfers."
    yield ''
    yield 'Dezelfde vragen en gewichten voor Qwen3.5-4B Q4_0, inclusief de volledige profielen'
    yield 'Deze tweede reeks heeft een nieuwe referentiemeting. De eerste twee regels per'
    yield 'diepte komen uit de brede proef. Teksten en gecontroleerde scores zijn gelijk.'
    yield 'Pos.  Reeks      Profiel    TTFT ms    32 t/s    64 t/s    ≥50   Vers gemiddeld'
    for d in depths:
        for mode,group in [('breed',data['wide']['q4']),('extra',data['extra']['p33'])]:
            for p in (('stock','portable') if mode=='breed' else ('stock','p32','p33')):
                z=group[d][p] if p!='p32' else data['extra']['p32'][d][p]
                yield f"{label(d):>4}  {mode:<9}  {p:<8} {fmt(z['ttft'],1):>9} {fmt(z['short']):>9} {fmt(z['medium']):>9} {z['hit']:>5}/4 {fmt(statistics.mean(z['fresh']),1):>14}"
    yield 'De twee reeksen zijn afzonderlijk uitgevoerd. Vergelijk met de eigen referentie.'
    for mode in ('p32','p33'):
        m=data['extra'][mode]['info']['meta'][1]
        yield f"Extra reeks {mode}, {m['skips']} van 173 gewichten behielden de originele indeling door de VRAM-grens."
    yield 'Bij een verschillend aantal kunnen de decodeertijden hierdoor ook verschillen.'
    yield ''
    yield 'Controle van inzet en uitvoerscores per model'

    yield 'Model                       Lagen    Sampler   BPE-hits   GDN    Gelijke FP32-scores'
    for k,row in data['wide'].items():
        q=row['info'];m=q['meta'][1]
        yield f"{names[k]:<26} {m['layers']:>6} {m['sampler']:>10} {m['prefix']:>10} {m['prep']:>6} {count(q['scores']):>21}"
    yield 'Sampler telt keren dat alleen de bewaarde geschiedenis is verwerkt. BPE telt'
    yield 'treffers in de tekstprefixcache. GDN telt de gefuseerde berekeningen van Q en K.'
    yield 'Een nul betekent dat dit pad niet actief was. Alle lagen stonden op de GPU.'
    yield ''
    for k,row in data['wide'].items():
        for d in depths:
            for profile in ('stock','portable'):
                q=row[d][profile]
                yield f"{k:<10} {label(d):>4} {profile:<9}  Uit {q['tokens']}  Vers {q['fresh']}  t/s {[round(v,2) for v in q['rates']]}  Herhaling gelijk {q['repeat_equal']}"
    yield ''
    yield 'Twee metingen per limiet zijn een verkenning en geen garantie van stabiliteit.'
    yield 'Gelijke scores betreffen steeds hetzelfde model en dezelfde gewichten. De'
    yield 'verschillende quantisaties zijn onderling geen test op identieke precisie.'

names={'q2':'Qwen3.5-2B Q4_0','q4':'Qwen3.5-4B Q4_0','q9':'Qwen3.5-9B Q4_0',
       'k4':'Qwen3.5-4B Q4_K_M','k5':'Qwen3.5-4B Q5_K_M','q8':'Qwen3.5-4B Q8_0',
       'gemma':'Gemma 4 E2B it Q4_0','lfm25':'LFM2.5-1.2B Q4_K_M','lfm3':'LFM3-1.7B Q4_K_M','ministral':'Ministral 3-3B Q4_0',
       'llama1':'Llama 3.2-1B it Q4_0','smol3':'SmolLM3-3B Q4_0'}
def answers():
    yield 'Opzoekvraag over archiefmap Zilverbeek, verwacht antwoord 6714'
    yield 'Maximaal 96 uitvoertokens. Beide profielen gaven per model hetzelfde antwoord.'
    yield ''
    for k,row in data['wide'].items():
        for d in depths:
            yield names[k]+'    '+label(d)
            yield row[d]['answer']
            yield ''

def detail():
    yield 'Fase 33    /    Deelmetingen'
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
    for k in ('stock','p32'):
        first,done=paired(k)
        yield f'Fase 33 tegen {k:>5}      {first:>2} keer eerder tekst     {done:>2} keer eerder klaar'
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
    yield 'Afgeronde reeksen met sensormetingen. De onderbroken meting staat apart.'
    yield 'Reeks           Proeven    Piek °C    Min. vrij MiB   Thermische vertraging µs'
    for label_,folder in [('Hoofd + API',''),('Breed','wide'),('Extra','extra')]:
        rows=list(csv.DictReader((o/folder/'driver/sensors.csv').open()))
        runs=list(csv.DictReader((o/folder/'driver/conditions.csv').open()))
        yield f"{label_:<14} {len(runs):>8} {max(int(x['temp_C']) for x in rows):>10} {min(int(x['free_MiB']) for x in rows):>16} {sum(int(x['thermal_us']) for x in runs):>26}"
for name,fn in [('Resultaten',summary),('Metingen',detail),('Modellen',models),('Antwoorden',answers)]:
    (o/(name+'.txt')).write_text('\n'.join(fn())+'\n')
from pressure33 import report as pressure
(o/'VRAM.txt').write_text('\n'.join(pressure(data))+'\n')
