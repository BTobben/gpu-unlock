"""Write Dutch text tables from the verified data, offline."""
from verify35 import root,read,all_checks,KEYS,PROFILES
import statistics as st
d=read(root/'summary.json')
assert d==all_checks()
models=d['models']
depths=('8192','16384')
names={'k4':'Q4_K_M','k5':'Q5_K_M'}
labels={'stock':'llama.cpp','p34':'Fase 34','p35':'Fase 35'}
def fmt(x,n=2):return f'{x:.{n}f}'.replace('.',',')
def diff(x,y):return f'{(x/y-1)*100:+.1f}%'.replace('.',',')
def number(x):return f'{x:,}'.replace(',','.')
def save(name,lines):(root/(name+'.txt')).write_text('\n'.join(lines).rstrip()+'\n')
def ctx(x):return str(int(x)//1024)+'K'
h=['FASE 35   |   Qwen3.5-4B op de GTX 1070', '',
   'Lokale chat-API met eerder ingelezen context. Elke cel omvat twaalf aanvragen',
   'uit drie serverstarts. Het totaal aantal uitvoertokens is gedeeld door de totale',
   'tijd van de verzoeken, inclusief de tijd tot de eerste tekst. Eenheid is tokens/s.',
   '', 'Quant   context  llama.cpp    Fase 34    Fase 35    t.o.v. 34    t.o.v. llama.cpp     ≥50 in fase 35']
for k in KEYS:
    for depth in depths:
        a,b,v=[models[k][p][depth] for p in PROFILES]
        h.append(f"{names[k]:8}{ctx(depth):>7}{fmt(a['api']):>11}{fmt(b['api']):>11}{fmt(v['api']):>11}{diff(v['api'],b['api']):>13}{diff(v['api'],a['api']):>19}{v['hits']:>12}/12")
h+=['','Generatie na het eerste token in tokens/s en mediane tijd tot de eerste tekst in ms','',
    'Quant   context  llama.cpp    Fase 34    Fase 35    t.o.v. 34      TTFT stock / 34 / 35']
for k in KEYS:
    for depth in depths:
        a,b,v=[models[k][p][depth] for p in PROFILES]
        tt=' / '.join(fmt(z['ttft'],0) for z in (a,b,v))
        h.append(f"{names[k]:8}{ctx(depth):>7}{fmt(a['decode']):>11}{fmt(b['decode']):>11}{fmt(v['decode']):>11}{diff(v['decode'],b['decode']):>13}{tt:>24}")
h+=['','Winst via de API ten opzichte van fase 34 per meetronde','','Quant   context  ronde 1    ronde 2    ronde 3']
for k in KEYS:
    for depth in depths:
        b,v=[models[k][p][depth] for p in ('p34','p35')]
        h.append(f"{names[k]:8}{ctx(depth):>7}"+''.join(f'{diff(x,y):>11}' for x,y in zip(v['by_run'],b['by_run'],strict=True)))
h+=['','Het verschil met fase 34 meet het effect van de nieuwe matrixmodule boven op',
    'de al bestaande optimalisaties. De vergelijking met llama.cpp omvat beide.',
    'De meetronde gebruikt twee vaste vragen per lengte. De uitvoering vindt plaats',
    'op een actieve desktop. Kleine verschillen zijn gevoelig voor achtergrondbelasting.',
    '', 'Zie Metingen.txt voor 32 en 64 tokens afzonderlijk, Kernels.txt voor de losse',
    'matrixproeven, Integriteit.txt voor de controles en GPU.txt voor het VRAM-gebruik.']
save('Resultaten',h)
l=['FASE 35   |   Afzonderlijke API-metingen', '',
   'De kolommen 32 en 64 tonen de gecombineerde snelheden voor elk antwoordformaat.',
   'TTFT en verwerking van de nieuwe invoer staan in ms. Snelheden in tokens/s.',
   'De vier individuele verzoeken per run zijn in chronologische volgorde weergegeven.']
for k in KEYS:
    for depth in depths:
        l+=['',names[k]+'    '+ctx(depth),'Ronde  profiel        API       32       64    TTFT  invoer  decode        individuele API-snelheden']
        for n,r in enumerate(d['runs'],1):
            for p in PROFILES:
                a=r[k][p][depth]
                l.append(f'{n:>3}    {labels[p]:10}'+''.join(f'{fmt(a[q],prec):>8}' for q,prec in [('api',2),('short',2),('medium',2),('ttft',1),('prompt_ms',1),('decode',2)])+'   '+''.join(f'{fmt(x):>9}' for x in a['rates']))
        l+=['','Gemiddelde doorvoer over alle drie de rondes']
        for p in PROFILES:
            a=models[k][p][depth]
            l.append(f"       {labels[p]:10}"+''.join(f'{fmt(a[q],prec):>8}' for q,prec in [('api',2),('short',2),('medium',2),('ttft',1),('prompt_ms',1),('decode',2)]))
save('Metingen',l)
def variant(t,k,r):
    if k==2560:
        if r==9216 or (r==8192 and t=='Q4_K') or (r==1024 and t=='Q5_K'):return 'quad'
        return 'pairu3'
    return 'quad2' if t=='Q5_K' else 'pair4'
l=['FASE 35   |   Geïsoleerde matrixmetingen', '',
   'Mediaan in microseconden per GPU-aanroep, dertien rondes met gewisselde volgorde.',
   'De tijden gebruiken synthetische gewichten en reeds gequantiseerde Q8_1-invoer.',
   'Het eenmalige ompakken van de gewichten valt buiten deze meting. Dezelfde matrix',
   'wordt herhaald. Vooral kleine matrices kunnen daardoor profiteren van de GPU-cache.',
   '', 'Eén token bij generatie', '',
   'Type   breedte    rijen     standaard   fase 35    variant   snelheidswinst']
for key,z in d['kernel'].items():
    t,k,r,n=key.split()
    if n!='1':continue
    v=variant(t,int(k),int(r))
    l.append(f"{t:6} {k:>7} {r:>8} {fmt(z['native']):>12} {fmt(z[v]):>9} {v:>10} {diff(z['native'],z[v]):>13}")
l+=['','Vier tokens samen. De launcher laat alle aanvragen met meerdere tokens bij fase 34.',
    'Deze tabel vergelijkt standaard llama.cpp met de snelste geteste alternatieve variant.',
    '', 'Type   breedte    rijen     standaard   alternatief     variant   snelheidswinst']
for key,z in d['kernel'].items():
    t,k,r,n=key.split()
    if n!='4':continue
    v=min((p for p in z if p!='native'),key=z.get)
    l.append(f"{t:6} {k:>7} {r:>8} {fmt(z['native']):>12} {fmt(z[v]):>13} {v:>11} {diff(z['native'],z[v]):>13}")
l+=['','quad en quad2 verwerken vier rijen tegelijk. pair4 en pairu3 verwerken twee',
    'rijen met een andere verdeling van de threads en lusuitrol. De exacte selectie',
    'staat in src/dispatch35.cuh. micro/micro.csv bevat alle ruwe tijdmetingen.',
    'De resultaten voor de afzonderlijke kernels zijn gebruikt om de variant te kiezen.',
    'De onafhankelijke metingen met echte gewichten staan in Resultaten.txt.']
save('Kernels',l)
s=sum(r[k]['p35']['scores'] for r in d['runs'] for k in KEYS)
e=d['edges']
l=['FASE 35   |   Integriteit van de uitvoer', '',
   number(s)+' FP32-scores gecontroleerd in de afzonderlijke API-herhalingen van fase 35.',
   number(sum(v['scores'] for v in e.values()))+' scores rechtstreeks byte voor byte vergeleken bij gewijzigde context.',
   number(sum(v['edits'] for v in e.values()))+' bewerkingen rond de grenzen van de recurrente checkpoints.',
   number(sum(v['kquant']['floats'] for v in e.values()))+' resultaten van de nieuwe matrixkernels rechtstreeks vergeleken.',
   '', 'Quant      matrices    tussenwaarden    gewijzigde vragen    herstelde toestanden    attention']
for k,v in e.items():
    c=v['kquant']
    l.append(f"{names[k]:8}{c['tests1']:>10}{number(c['floats']):>17}{v['edits']:>20}{v['loads']:>24}{v['verified']:>13}")
l+=['','Geen afwijking in de gevalideerde proeven. Dezelfde vragen werden in de drie',
    'meetrondes herhaald. De aantallen geven het totale controlewerk aan en omvatten',
    'dus herhaalde waarden. De scorecontroles vergelijken elk vocabulaire-element',
    'voor elk gegenereerd token van de controleantwoorden, inclusief stoptokens.',
    'De opzoekvraag over archiefmap Zilverbeek had als verwachte code 6714.']
for k in KEYS:
    l.append(names[k]+'    8K / 16K    '+' / '.join(d['runs'][0][k]['p35'][depth]['answer'] for depth in depths))
l+=['','Ook de afzonderlijke launcherproeven voor beide modellen kwamen overeen met',
    'llama.cpp voor chat, streaming, gewone completions, vaste sampling, JSON en',
    'gewijzigde vragen. De resultaten gelden voor deze invoer en deze modelversies.',
    'Ze bewijzen geen universele gelijkheid of inhoudelijke juistheid van elk antwoord.']
save('Integriteit',l)
l=['FASE 35   |   GPU-omstandigheden tijdens de API-proeven', '',
   'VRAM in MiB. Vrij is de laagste vrije ruimte. Extra telt alleen de nieuwe',
   'Q4_K- en Q5_K-kopieën. De Q6_K-kopie uit fase 34 staat daar los van.',
   'HW geeft de extra tijd in ms met thermische vertraging volgens de driver.',
   'De laatste twee kolommen tonen de gemeten piek per seconde voor andere',
   'processen tijdens de aanvragen en de eerste seconde erna. Ontbrekende',
   'proceswaarden tellen niet mee. De meting kan kortstondige belasting missen.',
   '', 'Ronde  quant     profiel      vrij   extra  overgeslagen   °C    HW    ander SM %    ander VRAM']
for i,r in enumerate(d['runs'],1):
    for k in KEYS:
        for p in PROFILES:
            v=r[k][p]
            q=v['dispatch'].get('kquant',{})
            l.append(f"{i:>3}    {names[k]:9} {labels[p]:10} {v['min_free']:5} {fmt(q.get('bytes',0)/2**20,1):>7} {q.get('skips',0):>12} {v['peak']:5} {fmt(v['thermal_us']/1000,1):>6} {v['external']['sm']:>12} {v['external']['fb']:>13}")
save('GPU',l)
