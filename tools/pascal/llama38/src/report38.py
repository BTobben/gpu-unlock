"""Reproduce the Dutch report using the archived per-request observations."""
from verify38 import *
z=all_checks()
def save(n,lines):(root/(n+'.txt')).write_text('\n'.join(lines)+'\n')
def fmt(x,n=2):return f'{x:.{n}f}'.replace('.',',')
def count(x):return f'{x:,}'.replace(',','.')
def change(x,y):return f'{100*(x/y-1):+.1f}%'.replace('.',',')
labels={'q4':'Qwen3.5-4B','q7':'Qwen2.5-7B-Instruct','q9':'Qwen3.5-9B'}
names={'stock':'llama.cpp','p37':'Fase 37','lean37':'Lean','p38':'Fase 38','mat38':'Matrix','att38':'Attention'}
def pair(a):return ' / '.join(fmt(v,0 if isinstance(v,int) else 2) if v is not None else '–' for v in a)
def title(k):return ['',labels[k]+'   ·   Q4_0','']
main=['FASE 38   |   API op de GTX 1070, warme context','',
    'Snelheden in tokens/s, inclusief de tijd tot de eerste tekst en het einde van de stream.',
    '32 en 64 zijn de antwoordlengtes. TTFT is de mediane tijd tot de eerste tekst in ms.',
    'Decode telt alleen de generatie na het eerste token. De laatste kolom telt losse verzoeken',
    'met minstens 50 tokens/s via de API. Elke regel bevat acht verzoeken uit twee rondes.']
detail=['FASE 38   |   Twee rondes op dezelfde kaart','',
        'De laatste acht getallen zijn de individuele API-snelheden in tijdsvolgorde.',
        'Per ronde zijn de antwoordlengtes 32, 64, 32 en 64 tokens.']
vram=['FASE 38   |   Geheugengebruik in MiB','',
      'Piek voor het serverproces tijdens de gemeten verzoeken, bemonsterd met nvidia-smi pmon.',
      'Per diepte staan ronde 1 en 2 naast elkaar. Een streep betekent geen bruikbare steekproef.',
      'Vrij is de kleinste vrije ruimte op de hele kaart gedurende de twee volledige runs.',
      'Kopie is de exacte omvang van de extra gewichtsindeling volgens de runtime.']
gpu=['FASE 38   |   Omstandigheden tijdens de metingen','',
     'Maximale temperatuur in °C, minimale vrije MiB en thermische vertraging in µs per volledige run.',
     'Extern is de gemiddelde en hoogste gemelde SM-belasting van andere processen in procent.',
     'Het meetvenster loopt tot één seconde na elk getimed verzoek vanwege het pmon-interval.',
     'Teams geeft de maximale gemelde MiB in de procesgroep weer. Nul betekent geen gemeten beslag.']
integrity=['FASE 38   |   Controle tegen ongewijzigde llama.cpp op hetzelfde GGUF-bestand','',
           'De controleproeven voor tekst en de opzoekvraag zijn gescheiden van de snelheidsmeting.',
           'De getallen tellen alle scores in de volledige woordenschat, inclusief herhaalde invoer.',
           'Het gaat steeds om bitgelijke eindige FP32-waarden. De bewerkingsproef vergelijkt de',
           'bytes rechtstreeks. De andere proeven vergelijken SHA-256 per volledige reeks scores.']
kernels=['FASE 38   |   CUDA-metingen in microseconden, lager is beter','',
         'Matrix per vorm, mediaan van 13 rondes. De snelste directe variant mag ook de native',
         'llama.cpp-kernel zijn. Aantal is de inventaris in het bestand, inclusief eventuele',
         'gefuseerde bewerkingen die via de bestaande backend blijven lopen.']
plan=read(root/'src/selection38.json')
tiles=read(root/'src/attplan38.json')
inv=read(root/'src/inventory38.json')
total=0
for k in KEYS:
    for dest in (main,detail,vram,gpu,integrity,kernels):dest.extend(title(k))
    main+=['Context  Profiel        API       32       64    TTFT    Decode    vs stock    vs F37     ≥50']
    vram+=['Profiel             8K                 16K            Vrij     Kopie']
    gpu+=['Profiel       Ronde    °C     Vrij    Thermisch    Extern gem / piek    Teams']
    runs=[r[k] for r in z['runs']]
    data=z['models'][k]
    for depth in ('8192','16384'):
        d=str(int(depth)//1024)+'K'
        for p in profiles(k):
            m=data[p][depth]
            main.append(f"{d:8} {names[p]:11} {fmt(m['api']):>6} {fmt(m['short']):>8} {fmt(m['medium']):>8} {fmt(m['ttft'],1):>7} {fmt(m['decode']):>9} {change(m['api'],data['stock'][depth]['api']):>11} {change(m['api'],data['p37'][depth]['api']):>9} {m['hits']:>5}/8")
            detail.append(f"{d:4} {names[p]:11} {pair(m['by_run']):>16}     "+'  '.join(fmt(x) for x in m['rates']))
        main.append('')
    for p in profiles(k):
        a,b=[pair([r[p][d]['server_mib'] for r in runs]) for d in ('8192','16384')]
        vram.append(f"{names[p]:11} {a:>18} {b:>19} {min(r[p]['min_free'] for r in runs):>8} {fmt(runs[0][p]['dispatch']['packed']/2**20,1):>9}")
        for i,r in enumerate(runs,1):
            q=r[p]; x=q['external']
            gpu.append(f"{names[p]:11} {i:>7} {q['peak']:>5} {q['min_free']:>8} {q['thermal_us']:>11} {fmt(x['mean_sm']):>12} / {x['sm']:>4} {q['teams']:>9}")
            total+=q['scores']
    e=z['edges'][k];total+=e['scores']
    integrity+=[f"{len(profiles(k))*2} runs met elk {count(runs[0]['p38']['scores'])} scores in zes controleantwoorden.",
        f"{e['edits']} wijzigingen over beide contexten, {count(e['scores'])} scores inclusief opwarming.",
        f"Buiten CUDA-graph capture vergeleken we {e['matrix']['checked']} matrices, {count(e['matrix']['floats'])} uitvoerwaarden.",
        f"Voor attention deden we {e['verified']} vergelijkingen en voor de Q6_K-uitvoerlaag {e['head']['tests']} vergelijkingen.",
        'De launcher gaf dezelfde antwoorden met en zonder streaming. De proef zonder sleutel gaf HTTP 401.']
    kernels+=['Breedte × rijen    Aantal     Native     Keuze       Tijd     Versnelling']
    for shape in mat.shapes[k]:
        v=z['kernel'][shape];p=plan[shape]
        kernels.append(f"{shape.replace(' ',' × '):16} {inv[k]['2 '+shape]:>7} {fmt(v['native']):>11} {p:>9} {fmt(v[p]):>10} {change(v['native'],v[p]):>13}")
    if k!='q4':
        kernels+=['','Attention op één query, mediaan van drie maskers. De referentie is llama.cpp.']
        for n in (8448,16640):
            shape=f"{128 if k=='q7' else 256} {n}"
            v=z['attention'][shape];p=tiles[shape]
            kernels.append(f"{n-256} tokens   referentie {fmt(v['0'])}   variant {p}   {fmt(v[p])}   {change(v['0'],v[p])}   bitgelijk {len(v)}/10")
total+=z['edges']['q9-mat38']['scores']
integrity+=['','9B met alleen de nieuwe matrixkernel doorliep ook de volledige bewerkingsproef',
            'en de launchertest. Alle scores kwamen weer overeen met een nieuwe stockmeting.']
integrity+=['',f'Totaal over alle API-controles en bewerkingsproeven samen {count(total)} overeenkomende scores.',
    'Gelijke uitvoer op deze selectie garandeert geen gelijkheid voor alle mogelijke vragen.',
    'Een fout die het basismodel al maakt, telt hier ook als overeenkomst.']
main+=['Matrix en Attention zijn afzonderlijke wijzigingen ten opzichte van fase 37.',
       'Lean is het 4B-profiel van fase 37 zonder de extra gewichtsindeling voor de tussenlagen.']
for n,r in [('Resultaten',main),('Metingen',detail),('VRAM',vram),('GPU',gpu),('Integriteit',integrity),('Kernels',kernels)]:save(n,r)
