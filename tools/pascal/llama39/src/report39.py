"""Reproduce the Dutch report using the archived per-request observations."""
from verify39 import *
z=all_checks()
def save(n,lines):(root/(n+'.txt')).write_text('\n'.join(lines)+'\n')
def fmt(x,n=2):return f'{x:.{n}f}'.replace('.',',')
def count(x):return f'{x:,}'.replace(',','.')
def change(x,y):return f'{100*(x/y-1):+.1f}%'.replace('.',',')
labels={'q4':'Qwen3.5-4B','q7':'Qwen2.5-7B-Instruct'}
names={'stock':'llama.cpp','p37':'Fase 37','lean37':'Lean','p38':'Fase 38','p39':'Fase 39'}
def pair(a):return ' / '.join(fmt(v,0 if isinstance(v,int) else 2) if v is not None else '–' for v in a)
def title(k):return ['',labels[k]+'   ·   Q4_0','']
main=['FASE 39   |   API op de GTX 1070, warme context','',
    'Snelheden in tokens/s, inclusief de tijd tot de eerste tekst en het einde van de stream.',
    '32 en 64 zijn de antwoordlengtes. TTFT is de mediane tijd tot de eerste tekst in ms.',
    'Decode telt alleen de generatie na het eerste token. De laatste kolom telt losse verzoeken',
    'met minstens 50 tokens/s via de API. Elke regel bevat acht verzoeken uit twee rondes.']
detail=['FASE 39   |   Twee rondes op dezelfde kaart','',
        'De laatste acht getallen zijn de individuele API-snelheden in tijdsvolgorde.',
        'Per ronde zijn de antwoordlengtes 32, 64, 32 en 64 tokens.']
vram=['FASE 39   |   Geheugengebruik in MiB','',
      'Piek voor het serverproces tijdens de gemeten verzoeken, bemonsterd met nvidia-smi pmon.',
      'Per diepte staan ronde 1 en 2 naast elkaar. Een streep betekent geen bruikbare steekproef.',
      'Vrij is de kleinste vrije ruimte op de hele kaart gedurende de twee volledige runs.',
      'Kopie is de exacte omvang van de extra gewichtsindeling volgens de runtime.']
gpu=['FASE 39   |   Omstandigheden tijdens de metingen','',
     'Maximale temperatuur in °C, minimale vrije MiB en thermische vertraging in µs per volledige run.',
     'Extern is de gemiddelde en hoogste gemelde SM-belasting van andere processen in procent.',
     'Het meetvenster loopt tot één seconde na elk getimed verzoek vanwege het pmon-interval.',
     'Teams geeft de maximale gemelde MiB in de procesgroep weer. Nul betekent geen gemeten beslag.']
integrity=['FASE 39   |   Controle tegen ongewijzigde llama.cpp op hetzelfde GGUF-bestand','',
           'De controleproeven voor tekst en de opzoekvraag zijn gescheiden van de snelheidsmeting.',
           'De getallen tellen alle scores in de volledige woordenschat, inclusief herhaalde invoer.',
           'Het gaat steeds om bitgelijke eindige FP32-waarden. De bewerkingsproef vergelijkt de',
           'bytes rechtstreeks. De andere proeven vergelijken SHA-256 per volledige reeks scores.']
kernels=['FASE 39   |   CUDA-metingen in microseconden, lager is beter','',
         'Matrix per vorm, mediaan van 21 rondes. De snelste directe variant mag ook de native',
         'llama.cpp-kernel zijn. Aantal is de inventaris in het bestand, inclusief eventuele',
         'gefuseerde bewerkingen die via de bestaande backend blijven lopen.']
plan=read(root/'src/selection39.json')
tiles=read(root/'src/attplan39.json')
inv=read(root/'src/inventory39.json')
total=0
p39total=0
budget=['FASE 39   |   Waar gaat de tijd heen?','',
    'Gemiddelden in milliseconden voor de vier verzoeken per antwoordlengte.',
    'Totale tijd omvat de hele stream. Het budget voor 50 tokens/s is 640 of 1.280 ms.',
    'Tekort is de gemiddelde tijd boven het budget. Een negatief tekort geeft ruimte over.',
    'Na eerste is de resterende tijd na de eerste niet-lege tekst, inclusief streamafsluiting.',
    'Als die kolom al boven het budget ligt, kan alleen een kortere TTFT de grens niet halen.',
    '','Model    Context   Tokens    Totaal     TTFT   Na eerste    Budget    Tekort']
for k in KEYS:
    for dest in (main,detail,vram,gpu,integrity,kernels):dest.extend(title(k))
    main+=['Context  Profiel        API       32       64    TTFT    Decode    vs stock    vs F37    vs F38    ≥50']
    vram+=['Profiel             8K                 16K            Vrij     Kopie']
    gpu+=['Profiel       Ronde    °C     Vrij    Thermisch    Extern gem / piek    Teams']
    runs=[r[k] for r in z['runs']]
    data=z['models'][k]
    for depth in ('8192','16384'):
        d=str(int(depth)//1024)+'K'
        for p in profiles(k):
            m=data[p][depth]
            main.append(f"{d:8} {names[p]:11} {fmt(m['api']):>6} {fmt(m['short']):>8} {fmt(m['medium']):>8} {fmt(m['ttft'],1):>7} {fmt(m['decode']):>9} {change(m['api'],data['stock'][depth]['api']):>11} {change(m['api'],data['p37'][depth]['api']):>9} {change(m['api'],data['p38'][depth]['api']):>10} {m['hits']:>5}/8")
            detail.append(f"{d:4} {names[p]:11} {pair(m['by_run']):>16}     "+'  '.join(fmt(x) for x in m['rates']))
        main.append('')
        for length in (32,64):
            req=[x for q in (root,root/'repeat2') for x in rows(q/'raw'/f'{k}-p39-chat-wide-clean.jsonl') if x['stage']!='audit' and x['depth']==int(depth) and x['limit']==length]
            assert len(req)==4
            wall=1000*st.mean(x['wall'] for x in req)
            tt=1000*st.mean(x['deltas'][0] for x in req)
            budget.append(f"{k:8} {d:7} {length:8} {fmt(wall,1):>10} {fmt(tt,1):>8} {fmt(wall-tt,1):>11} {length*20:>9} {fmt(wall-length*20,1):>9}")
    for p in profiles(k):
        a,b=[pair([r[p][d]['server_mib'] for r in runs]) for d in ('8192','16384')]
        vram.append(f"{names[p]:11} {a:>18} {b:>19} {min(r[p]['min_free'] for r in runs):>8} {fmt(runs[0][p]['dispatch']['packed']/2**20,1):>9}")
        for i,r in enumerate(runs,1):
            q=r[p]; x=q['external']
            gpu.append(f"{names[p]:11} {i:>7} {q['peak']:>5} {q['min_free']:>8} {q['thermal_us']:>11} {fmt(x['mean_sm']):>12} / {x['sm']:>4} {q['teams']:>9}")
            total+=q['scores']
    e=z['edges'][k];total+=e['scores']
    p39total+=sum(r['p39']['scores'] for r in runs)+e['scores']
    integrity+=[f"{len(profiles(k))*2} runs met elk {count(runs[0]['p38']['scores'])} scores in zes controleantwoorden.",
        f"{e['edits']} wijzigingen over beide contexten, {count(e['scores'])} scores inclusief opwarming.",
        f"Buiten CUDA-graph capture vergeleken we {e['matrix']['checked']} matrices, {count(e['matrix']['floats'])} uitvoerwaarden.",
        f"Voor attention deden we {e['verified']} vergelijkingen en voor de Q6_K-uitvoerlaag {e['head']['tests']} vergelijkingen.",
        'De launcher gaf dezelfde antwoorden met en zonder streaming. De proef zonder sleutel gaf HTTP 401.']
    if k=='q4':
        kernels+=['Type    Breedte × rijen    Aantal    Native   Fase 38    Keuze   Fase 39     vs F38']
        for shape in mat.shapes:
            tp,w,r=shape.split()
            name={'2':'Q4_0','3':'Q4_1','13':'Q5_K'}[tp]
            v=z['kernel'][shape];p=plan[shape]
            old=v.get('p38',v['native'])
            dims=w+' × '+r
            kernels.append(f"{name:7} {dims:16} {inv[k][shape]:>7} {fmt(v['native']):>9} {fmt(old):>9} {p:>8} {fmt(v[p]):>9} {change(old,v[p]):>10}")
    else:
        kernels+=['Attention op één query. Mediaan over vijf maskers. ID 0 is llama.cpp en ID 1 de indeling uit fase 38.']
        for n in (8448,16640):
            shape=f"128 {n}"
            v=z['attention'][shape];p=tiles[shape]
            kernels.append(f"{n-256} tokens   llama.cpp {fmt(v['0'])}   fase 38 {fmt(v['1'])}   variant {p}   {fmt(v[p])}   vs F38 {change(v['1'],v[p])}   bitgelijk {len(v)}/12")
integrity+=['',f'Fase 39 zelf leverde {count(p39total)} gelijke scores op.']
integrity+=['',f'Totaal over alle API-controles en bewerkingsproeven samen {count(total)} overeenkomende scores.',
    'Gelijke uitvoer op deze selectie garandeert geen gelijkheid voor alle mogelijke vragen.',
    'Een fout die het basismodel al maakt, telt hier ook als overeenkomst.']
main+=['Fase 39 wijzigt de 4B-matrixkernels en de 7B-attention ten opzichte van fase 38.',
       'Lean is het 4B-profiel van fase 37 zonder de extra gewichtsindeling voor de tussenlagen.']
for n,r in [('Resultaten',main),('Tijdbudget',budget),('Metingen',detail),('VRAM',vram),('GPU',gpu),('Integriteit',integrity),('Kernels',kernels)]:save(n,r)
