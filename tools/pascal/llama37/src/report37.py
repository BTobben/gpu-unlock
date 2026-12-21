"""Write the same text tables from the released or repeated measurements."""
from verify37 import *
z=all_checks()
runs=z['runs']
names=dict(lfm25='LFM2.5 1.2B Q4_K_M',lfm3='LFM3 1.7B Q4_K_M',q08='Qwen3.5 0.8B Q4_K_M',q25='Qwen3.5 2B Q5_K_M',
           q4='Qwen3.5 4B Q4_0',k4='Qwen3.5 4B Q4_K_M',k5='Qwen3.5 4B Q5_K_M',q7='Qwen2.5 7B Q4_0',q9='Qwen3.5 9B Q4_0')
order=('q9','q7','q4','k4','k5','q25','q08','lfm3','lfm25')
def write(file,lines):
    (root/(file+'.txt')).write_text('\n'.join(x.rstrip() for x in lines)+'\n')
def value(v):return f'{v:.1f}' if v is not None else '–'
def vs(a,b):return f'{100*(a/b-1):+.1f}%'
def process(k,p,d):
    vals=[r[k][p][d]['server_mib'] for r in runs if r[k][p][d]['server_mib'] is not None]
    return (st.mean(vals) if vals else None,len(vals))
def saved(a,b):return value(a-b) if a and b else '–'
def extra(k):
    w,r=SHAPES[k]
    return w//256*r*210/1048576 if k!='q08' else 0
a=['FASE 37   |   GTX 1070   |   Lokale streaming-API','',
   'Tokens/s inclusief de tijd tot het eerste tekstfragment. Elk profiel kreeg',
   'per contextlengte acht vervolgvragen met vooraf ingelezen achtergrond.',
   'Stock gebruikt llama.cpp b13525. Oud is p36 voor de zes K-quantbestanden.',
   'Voor Q4_0 op 4B en 9B is dit het in fase 36 meegeleverde p34. Voor 7B',
   'is het een nieuwe controle met de oude kopieermethode. Er was voor dit',
   'bestand geen fase 36-profiel. Lean is de extra 4B-proef zonder kopieën',
   'van de Q4_0- en andere tussenlagen. ≥50 geldt voor p37.','',
   'Model                  Context   Stock      Oud      p37     Lean   vs stock   vs oud    ≥50']
b=['FASE 37   |   Doorvoer en spreiding per ronde','',
   'API, 32, 64 en generatie in tokens/s. TTFT is de mediaan in ms. Nieuwe',
   'invoer geeft het bereik van het aantal opnieuw berekende prompttokens.',
   'De generatiekolom gebruikt de servertijd na het eerste token.','',
   'Model   Profiel    Context Ronde     API      32      64    TTFT   Generatie   Nieuw  ≥50']
c=['FASE 37   |   Servergeheugen per context in MiB','',
   'Getoond wordt het gemiddelde van de gemeten serverpieken over de beschikbare',
   'rondes. pmon meet eens per seconde en kan korte pieken of hele korte',
   'verzoeken missen. N geeft het aantal beschikbare rondes per profiel, in',
   'de volgorde van de kolommen. Het slot is altijd 17.408 tokens groot.',
   'Het verschil oud min p37 omvat de hele server. Q6 vrij is de vervallen',
   'allocatie voor een extra indeling van de uitvoerlaag, exact uit de vorm',
   'en de logbestanden. Het originele GGUF blijft geladen. De 0.8B-variant',
   'gebruikte ook in fase 36 geen extra kopie. Voor 7B is oud een nieuwe proef.','',
   'Model                Context    Stock      Oud      p37     Lean   Oud−37  Q6 vrij        N']
g=['FASE 37   |   Omstandigheden tijdens de API-proeven','',
   'Maximale temperatuur, minimaal vrij VRAM op de kaart en cumulatieve tellers',
   'per procesduur. Extern SM toont gemiddelde en maximum. Mem en MiB tonen',
   'pieken van de overige processen samen in de meetvensters inclusief één',
   'seconde uitloop. Procesgegevens hebben een resolutie van circa één seconde.',
   'Teams omvat alleen herkende procesnamen. Andere processen kunnen ook',
   'onder de desktop, browser of overige applicaties vallen.','',
   'Model  Profiel Ronde   °C  Vrij MiB   Cap µs   Thermal µs   Brake µs   Gem. / max SM %   Mem %   MiB  Teams MiB']
h=['FASE 37   |   Uitvoer en precisie','',
   'Volledige FP32-scores per geteste fase 37-variant. De API-kolom bevat de',
   'aparte audits in beide rondes. De editkolom omvat ook de opwarmverzoeken.',
   'Q6-rijen telt afzonderlijk vergeleken FP32-uitvoerwaarden van de projectie.',
   'Alle vergelijkingen gebruiken standaard llama.cpp en hetzelfde GGUF.','',
   'Model                    API-scores    Edits   Edit-scores    Q6-rijen']
for k in order:
    name=names[k];old=prior(k)
    for variant,tag in [(k,'p37')]+([('lean37','lean37')] if k=='q4' else []):
        e=z['edges'][variant]
        h.append(f"{name if variant==k else '4B Q4_0 lean37':21} {sum(v[k][tag]['scores'] for v in runs):13} {e['edits']:8} {e['scores']:13} {e['head']['floats']:11}")
    for d in ('8192','16384'):
        v={p:t[d]['api'] for p,t in z['models'][k].items()}
        x=v['p37']
        a.append(f"{name:21} {d:>7} {v['stock']:7.2f} {v[old]:8.2f} {x:8.2f} {(format(v['lean37'],'.2f') if 'lean37' in v else '–'):>8} {vs(x,v['stock']):>10} {vs(x,v[old]):>8} {z['models'][k]['p37'][d]['hits']:4}/8")
        mem=[process(k,p,d) for p in profiles(k)]
        nums='/'.join(str(n) for v,n in mem)
        stock,prev,cur,lean=([v for v,n in mem]+[None])[:4]
        c.append(f"{name:20} {d:>6} {value(stock):>8} {value(prev):>8} {value(cur):>8} {value(lean):>8} {saved(prev,cur):>8} {extra(k):8.2f} {nums:>8}")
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
    'Model                 Context    TTFT stock / oud / 37       Generatie stock / oud / 37']
for k in order:
    for d in ('8192','16384'):
        v=[z['models'][k][p][d] for p in ('stock',prior(k),'p37')]
        a.append(f"{names[k]:21} {d:>6}    "+' / '.join(f"{r['ttft']:6.1f}" for r in v)+'      '+' / '.join(f"{r['decode']:6.2f}" for r in v))
a+=['','De doorvoer deelt het totale aantal tokens door de totale tijd.',
    'Zie Metingen.txt voor spreiding tussen rondes en antwoordlengtes.']
h+=['','De getimede antwoorden hadden dezelfde tekst, lengte en stopreden als de',
    'referentie. De SHA-256 van de volledige FP32-scorevectoren kwam overeen',
    'voor alle auditvragen. De contextproef controleerde scores byte voor byte',
    'en vergeleek alle gegenereerde token-ID’s. De launcherproeven omvatten',
    'streaming, vaste seeds, gewijzigde invoer, een frequentiestraf, JSON-modus',
    'en HTTP 401 voor een ontbrekende sleutel.','',
    'Dit garandeert geen gelijkheid voor elke mogelijke invoer en zegt op zich',
    'niets over de inhoudelijke juistheid van een antwoord.','',
    'Antwoord van stock en fase 37 op de archiefvraag. Gezocht werd 6714.']
for k in order:
    for d in ('8192','16384'):
        h.append(f"{k:7} {d:>6}   "+json.dumps(runs[0][k]['p37'][d]['answer'],ensure_ascii=False))
h+=['','Korte launchertest met twee cachetoestanden. Stock en de bijbehorende',
    'fase 37-variant moeten per toestand hetzelfde antwoord geven. De laatste',
    'kolom vergelijkt de twee toestanden onderling binnen de standaardserver.',
    '','Model    Eerste invoer   Hergebruikt   Opnieuw berekend   Zelfde tekst']
for k in order:
    item=read(root/'smoke/checks'/('api-'+k+'-stock.json'))
    cold,warm=item['cold'],item['warm']
    h.append(f"{k:7} {cold['fresh']:14} {warm['cached']:13} {warm['fresh']:18}   {'ja' if cold['text']==warm['text'] else 'nee'}")
plan=read(root/'src/selection37.json')
kern=['FASE 37   |   Q6_K-uitvoerlaag met één invoertoken','',
      'Medianen per aanroep in µs. Packed is de volledige extra kopie volgens',
      'de oude methode, ook voor de twee vormen zonder eerder kopieerprofiel.',
      'De tabel gebruikt de vaste serverkeuze. Deze synthetische proef stuurt',
      'de selectie en meet geen API-doorvoer. Zie Methode.txt voor de codes.','',
      'Breedte    Rijen    Native    Packed   Keuze        p37   vs native   vs packed']
for key,v in z['kernel'].items():
    w,r=key.split()
    q=plan[key]
    kern.append(f"{w:>7} {r:>8} {v['native']:9.2f} {v['packed']:9.2f}  {q:>6}  {v[q]:9.2f} {vs(v['native'],v[q]):>11} {vs(v['packed'],v[q]):>11}")
for filename,lines in [('Resultaten',a),('Metingen',b),('VRAM',c),('GPU',g),('Integriteit',h),('Kernels',kern)]:write(filename,lines)
