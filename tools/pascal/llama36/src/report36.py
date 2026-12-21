"""Recompute the Dutch text tables from the verified per-request telemetry."""
from verify36 import *
z=all_checks()
runs=z['runs']
names=dict(lfm25='LFM2.5 1.2B Q4_K_M',lfm3='LFM3 1.7B Q4_K_M',q08='Qwen3.5 0.8B Q4_K_M',q25='Qwen3.5 2B Q5_K_M',k4='Qwen3.5 4B Q4_K_M',k5='Qwen3.5 4B Q5_K_M')
def write(file,lines):
    (root/(file+'.txt')).write_text('\n'.join(x.rstrip() for x in lines)+'\n')
def pct(a,b):return 100*(a/b-1)
def full(k):return 'p35' if k in PREVIOUS else 'port'
def value(v):return f'{v:.2f}' if v is not None else '–'
def avg(vals):return st.mean(x for x in vals if x is not None) if any(vals) else None
def process(k,p,d):return avg([r[k][p][str(d)]['server_mib'] for r in runs])
def packed(k,p):return runs[0][k][p]['dispatch'].get('kquant',{}).get('bytes',0)/1048576
def vs(a,b):return f'{pct(a,b):+.1f}%' if b else '–'
a=['FASE 36   |   GTX 1070   |   Streaming via de lokale OpenAI-compatibele API','',
   'Alle snelheden in tokens/s inclusief de tijd tot het eerste tekstfragment.',
   'De context is vooraf gevuld. Per regel en profiel zijn acht antwoorden',
   'gemeten in ronde 2 en 3, vier van 32 en vier van 64 tokens. In ronde 1',
   'lagen de basismetingen en de nieuwe kernels ver uit elkaar. Zie onderaan',
   'voor de gecombineerde doorvoer inclusief die eerste ronde.',
   'Stock is llama.cpp b13525. Basis is p34 voor LFM en base voor 0.8B en 2B.',
   'Vol is de originele fase 35 voor 4B en de nieuwe port van dezelfde methode',
   'voor de vier overige bestanden. Compact is fase 36. Zie ook Methode.txt.','',
   'Model                  Context   Stock   Basis     Vol  Compact   vs stock  vs basis  vs vol  ≥50']
b=['FASE 36   |   Doorvoer per ronde en per antwoordlengte','',
   'API, 32, 64 en generatie in tokens/s. TTFT is de mediaan in ms. Nieuwe',
   'invoer geeft het bereik van het aantal opnieuw berekende prompttokens.',
   'De generatiekolom gebruikt de servertijd na het eerste token.','',
   'Model   Profiel    Context Ronde     API      32      64    TTFT   Generatie   Nieuw  ≥50']
c=['FASE 36   |   Videogeheugen in MiB','',
   'Server toont het gemiddelde van beschikbare procespieken tijdens de gemeten',
   'aanvragen op die contextlengte. pmon meet eens per seconde en kan korte',
   'pieken missen. K-vol en K-36 zijn de exacte extra allocaties van de geteste',
   'K-kernels. De overige buffers, waaronder de uitvoerlaag en de KV-cache,',
   'tellen mee in de servermetingen. Het slot is in alle runs 17.408 tokens.',
   'Vol is p35 voor beide 4B-modellen en de nieuwe port voor de andere vier.','',
   'Model                Context    Stock      Vol       36  Bespaard   36−stock    K-vol     K-36']
g=['FASE 36   |   Omstandigheden tijdens de API-proeven','',
   'Maximale temperatuur, minimaal vrij VRAM op de kaart en cumulatieve tellers',
   'per procesduur. Extern SM toont gemiddelde en maximum. Mem en MiB tonen pieken van de',
   'overige processen samen in de meetvensters inclusief één seconde uitloop.',
   'De metingen van andere processen hebben een resolutie van circa één seconde.',
   'Teams omvat uitsluitend herkende procesnamen. Andere processen kunnen ook',
   'onder de desktop, browser of overige applicaties vallen.','',
   'Model  Profiel Ronde   °C  Vrij MiB   Cap µs   Thermal µs   Brake µs    Gem. / max SM %   Mem %   MiB  Teams MiB']
h=['FASE 36   |   Uitvoer en precisie','',
   'De tabel telt de nagekeken FP32-scores van fase 36. De API-kolom geldt',
   'voor alle drie de rondes. De editkolom omvat ook de opwarmverzoeken in die',
   'proef. Rijen zijn de elementen van afzonderlijk gecontroleerde K-producten.',
   'Direct telt de matrices zonder tabel. Alle waarden zijn binnen hetzelfde',
   'GGUF vergeleken met standaard llama.cpp.','',
   'Model                   API-scores   Edits   Edit-scores  K-matrices  Direct      Rijen']
for k in KEYS:
    name=names[k]
    old=full(k)
    base=None if k in PREVIOUS else profiles(k)[1]
    matrix=z['edges'][k]['kquant']
    h.append(f"{name:21} {sum(v[k]['p36']['scores'] for v in runs):12} {z['edges'][k]['edits']:7} {z['edges'][k]['scores']:13} {matrix['tests1']:11} {matrix['direct']:7} {matrix['floats']:10}")
    for d in ('8192','16384'):
        v={p:t[d]['api'] for p,t in z['models'][k].items()}
        x=v['p36']
        a.append(f"{name:21} {d:>7} {v['stock']:7.2f} {value(v.get(base)):>7} {v[old]:7.2f} {x:8.2f} {vs(x,v['stock']):>10} {vs(x,v.get(base)):>9} {vs(x,v[old]):>7} {z['models'][k]['p36'][d]['hits']:3}/8")
        st0,prev,cur=[process(k,p,d) for p in ('stock',old,'p36')]
        c.append(f"{name:20} {d:>6} {value(st0):>8} {value(prev):>8} {value(cur):>8} {value(prev-cur if prev and cur else None):>9} {value(cur-st0 if cur and st0 else None):>10} {packed(k,old):8.2f} {packed(k,'p36'):8.2f}")
    for p in profiles(k):
        for i,r in enumerate(runs,1):
            t=r[k][p]
            e=t['external']
            g.append(f"{k:7} {p:7} {i:5} {t['peak']:4} {t['min_free']:9} {t['cap_us']:8} {t['thermal_us']:12} {t['brake_us']:10} {e['mean_sm']:10.1f} / {e['sm']:4} {e['mem']:7} {e['fb']:5} {t['teams']:10}")
            for d in ('8192','16384'):
                u=t[d]
                fresh=f"{min(u['fresh'])}–{max(u['fresh'])}"
                b.append(f"{k:7} {p:9} {d:>7} {i:5} {u['api']:7.2f} {u['short']:7.2f} {u['medium']:7.2f} {u['ttft']:7.1f} {u['decode']:11.2f} {fresh:>8} {u['hits']:3}/4")
a+=['','TTFT in ms en generatiesnelheid in tokens/s na het eerste token','',
    'Model                 Context    TTFT stock / vol / 36       Generatie stock / vol / 36']
for k in KEYS:
    for d in ('8192','16384'):
        v=[z['models'][k][p][d] for p in ('stock',full(k),'p36')]
        a.append(f"{names[k]:21} {d:>6}    "+' / '.join(f"{r['ttft']:6.1f}" for r in v)+'      '+' / '.join(f"{r['decode']:6.2f}" for r in v))
a+=['','≥50 telt individuele aanvragen die minstens 50 tokens/s haalden. De',
    'gemiddelde doorvoer deelt het totale aantal tokens door de totale tijd.',
    'Zie Metingen.txt voor spreiding tussen rondes en antwoordlengtes.']
a+=['','Alle drie de rondes samen, twaalf antwoorden per profiel en lengte','',
    'Model                 Context    Stock   Basis     Vol      36    vs stock   vs vol   ≥50']
for k in KEYS:
    for d in ('8192','16384'):
        v={p:t[d]['all_rates'] for p,t in z['models'][k].items()}
        x=v['p36']
        a.append(f"{names[k]:21} {d:>6} {v['stock']:8.2f} {value(v.get('base',v.get('p34'))):>7} {v[full(k)]:7.2f} {x:7.2f} {vs(x,v['stock']):>11} {vs(x,v[full(k)]):>8} {z['models'][k]['p36'][d]['all_hits']:4}/12")
h+=['','Alle gecontroleerde API-antwoorden hadden dezelfde tekst, lengte en',
    'stopreden als de referentie. De SHA-256 van de volledige FP32-scorevectoren',
    'kwam overeen voor alle auditvragen. De contextproef controleerde scores',
    'byte voor byte en vergeleek ook alle gegenereerde token-ID’s. De zes',
    'launcherparen gaven dezelfde uitvoer met en zonder streaming, bij vaste',
    'seeds, gewijzigde invoer, een frequentiestraf en JSON-modus. Verzoeken',
    'zonder vereiste sleutel gaven HTTP 401.','',
    'Overeenkomst betekent dat de optimalisatie de geteste resultaten behield.',
    'Dit garandeert geen gelijkheid voor elke mogelijke invoer en zegt op zich',
    'niets over de inhoudelijke juistheid van een antwoord.','',
    'Antwoord van stock en fase 36 op de archiefvraag. Gezocht werd 6714.']
for k in KEYS:
    for d in ('8192','16384'):
        h.append(f"{k:7} {d:>6}   "+json.dumps(runs[0][k]['p36'][d]['answer'],ensure_ascii=False))
plan=read(root/'src/selection36.json')
kern=['FASE 36   |   Eén invoertoken per matrixproduct','',
      'Medianen per aanroep in µs. Bij port hoort de volledige extra kopie.',
      'raw leest de GGUF-indeling. m gebruikt 16 en d 20 bytes per 256 gewichten.',
      'native gebruikt de standaardkernel. Het achtervoegsel selecteert de',
      'werkverdeling uit selection36.py. De tabel gebruikt de vaste serverkeuze.',
      'Deze synthetische proef stuurt de selectie en meet geen API-doorvoer.','',
      'Type    Breedte    Rijen    Native   Port          µs    Fase 36       µs    vs native']
for key,v in z['kernel'].items():
    typ,w,r=key.split()
    old,q=plan[key]['port'],plan[key]['p36']
    kern.append(f"{typ:7} {w:>7} {r:>8} {v['native']:9.3f}   {old:<7} {v[old]:8.3f}    {q:<7} {v[q]:8.3f}   {vs(v['native'],v[q]):>8}")
c+=['','Beschikbare rondes met ten minste één pmon-sample tijdens een verzoek.',
    'Ontbrekende samples blijven buiten het gemiddelde. De exacte K-allocaties',
    'komen uit de serverlogs en zijn in alle drie de rondes gecontroleerd.','',
    'Model                 Context    Stock    Vol    36']
for k in KEYS:
    for d in ('8192','16384'):
        n=[sum(q[k][p][d]['server_mib'] is not None for q in runs) for p in ('stock',full(k),'p36')]
        c.append(f"{names[k]:21} {d:>6}     {n[0]}/3     {n[1]}/3   {n[2]}/3")
for filename,lines in [('Resultaten',a),('Metingen',b),('VRAM',c),('GPU',g),('Integriteit',h),('Kernels',kern)]:write(filename,lines)
