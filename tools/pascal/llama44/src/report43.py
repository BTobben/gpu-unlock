"""Generate the Dutch tables only after the integrity gates pass."""
from verify43 import *
def write(name,lines):
    (root/(name+'.txt')).write_text('\n'.join(lines)+'\n')
def fmt(x,n=2):
    return f'{x:.{n}f}'.replace('.',',')
def change(x,y):
    return f'{100*(x/y-1):+.2f}%'.replace('.',',')
def render(data):
    a=data['aggregate']
    runs=data['runs']
    k=data['kernels']
    desc={'stock':'llama.cpp','p41':'Fase 41','p42':'Fase 42','p43':'Fase 43'}
    res=['FASE 43   |   Qwen3.5-4B Q4_0 op één GTX 1070','',
         'Pure generatie in tokens/s na het eerste token. Drie rondes, twaalf',
         'antwoorden per profiel en context. De API-kolom telt de hele wachttijd mee.',
         'Fase 43 gebruikt de nieuwe Q6_K-uitvoerlaag op basis van fase 41.','',
         'Context   Profiel     Generatie      Min      Max   ≥60    API    vs. 41    vs. 42  vs. stock']
    rounds=['FASE 43   |   Drie rondes op dezelfde kaart','',
        'Snelheid in tokens/s. Piektemperatuur in °C, vrij VRAM in MiB.',
        'SM is de piek van overige processen rond de getimede verzoeken.',
        'Vermogen en thermisch geven de gemelde begrenzingsduur in µs.','',
        'Ronde  Profiel       8K      16K    °C   Vrij   SM   Vermogen  Thermisch']
    measurements=['FASE 43   |   Individuele streamingverzoeken','',
         'Ronde Profiel     Context   Tokens  Beurt  Generatie   API    TTFT (ms)']
    for i,run in enumerate(runs):
        for p,q in run.items():
            rounds.append(f"{i+1:>3}    {desc[p]:<11}{fmt(q['8192']['decode']):>6}  {fmt(q['16384']['decode']):>7}   {q['peak']:>3}  {q['min_free']:>5}  {q['external']['sm']:>3}% {q['cap_us']:>9} {q['thermal_us']:>10}")
            folder=[root,root/'repeat2',root/'repeat3'][i]
            for x in rows(folder/'raw'/f'q4-{p}-chat-wide-clean.jsonl'):
                if x['stage']=='audit':continue
                measurements.append(f"{i+1:>3}   {desc[p]:<11} {x['depth']:>6}   {x['limit']:>5}     {1+(x['stage']=='second')}      {fmt(decode([x])):>6}  {fmt(x['limit']/x['wall']):>6}  {fmt(1000*x['deltas'][0],1):>8}")
    for d in ('8192','16384'):
        for p,label in desc.items():
            q=a[p][d];v=q['decode'];r=q['individual']
            res.append(f"{int(d)//1024:>2}K       {label:<12}{fmt(v):>7}   {fmt(min(r)):>6}   {fmt(max(r)):>6}  {q['hits60']:>2}/12 {fmt(q['api']):>6}  {change(v,a['p41'][d]['decode']):>8}  {change(v,a['p42'][d]['decode']):>8}  {change(v,a['stock'][d]['decode']):>8}")
        res.append('')
    res+=['Extra schrijfproef met 192 tokens. Twee antwoorden per context en profiel.',
          'Deze proef telt afzonderlijk van de hoofdtabel.','',
          'Context   Profiel      Eerste   Herhaling  Samen']
    for d in ('8192','16384'):
        for p,q in data['long'].items():
            v=q[d];x,y=v['individual']
            res.append(f"{int(d)//1024:>2}K       {desc[p]:<11} {fmt(x):>7}    {fmt(y):>7}   {fmt(v['decode']):>6}")
    res+=['','Tijd per generatiestap tegenover de benodigde 16,67 ms bij 60 tokens/s']
    for d in ('8192','16384'):
        ms=1000/a['p43'][d]['decode']
        res.append(f"{int(d)//1024:>2}K   {fmt(ms)} ms per stap. Nog {fmt(ms-1000/60)} ms te besparen.")
    res+=['','Precisie ten opzichte van standaard llama.cpp met dezelfde GGUF','',
        'Alle getimede teksten, stopredenen en tokenaantallen kwamen overeen.',
        'De afzonderlijke controles van de volledige FP32-logits waren bitgelijk.',
        'Aantal gecontroleerde logits per proef voor fase 43','',
        f"  3 × {runs[0]['p43']['scores']} bij de gewone replay",
        f"  {data['first_scores']} bij eerste verwerking en replay",
        f"  {data['edge']['scores']} bij {data['edge']['edits']} bewerkingen",
        f"  {data['branches']['scores']} bij {data['branches']['edits']} wisselingen",
        f"  {192*2*248320} bij de langere antwoorden",'',
        'De proeven overlappen. Dit is geen bewijs voor iedere mogelijke invoer.',
        'Gezamenlijke verificatie is uitsluitend in de aparte proef gemeten.']
    write('Resultaten',res);write('Rondes',rounds);write('Metingen',measurements)
    lines=['FASE 43   |   Uitvoerlaag Q6_K, 2560 × 248320','',
        'Mediane tijd in microseconden voor dezelfde Q8_1-invoer. Iedere rij',
        'betreft één aanroep met alle kolommen of evenveel losse aanroepen.',
        'De GPU-tijd voor het vooraf plaatsen van de gewichten valt erbuiten.','',
        'Kolommen  Los standaard   Los 41/42  Samen standaard   Fase 43   Versnelling']
    for c,code in [(1,'431'),(2,'211'),(4,'431')]:
        v=k[c]['times']
        lines.append(f"{c:>5}      {fmt(v['serial'],1):>10}   {fmt(v['p41'],1):>9}        {fmt(v['batch'],1):>9}   {fmt(v[code],1):>8}     {fmt(v['p41']/v[code])}×")
    v=k[1]['times']
    lines+=['',f"De eenkolomskernel bespaart {fmt(v['p41']-v['431'],1)} µs per aanroep (tijd {change(v['431'],v['p41'])}).",
            'De snelheid van twee of vier kolommen is vergeleken met losse aanroepen',
            'van fase 41. Deze kernels verwerken al beschikbare activaties.',
            'Voor twee kolommen is variant 211 gebruikt en voor één en vier variant 431.',
            'Alle twaalf nieuwe varianten waren bitgelijk aan seriële llama.cpp.',
            'De standaardbatch rekent in een andere volgorde. Aantal afwijkende',
            'logits over drie sets willekeurige invoer, per meetreeks','']
    for c in (1,2,4):lines.append(f"{c} kolom(men)    {k[c]['diff'][0]} van {3*c*248320}")
    lines+=['','Het afzonderlijke experiment met het hele model gebruikt de directe',
            'lezing van Q6_K (410). De extra kopie van 497,31 MiB is alleen voor de',
            'eenkolomskernel in de server en de losse proeven met voorbereide gewichten.']
    write('Kernels',lines)
    lines=['FASE 43   |   Gezamenlijke verificatie van 48 bekende tokens','',
        'De invoer komt uit een eerdere seriële generatie. De kolom ms geeft de',
        'mediane duur van 48 gecontroleerde posities uit drie herhalingen.',
        'Voorstelkosten en het terugdraaien van afgewezen tokens ontbreken.',
        'Deze tijden zijn geen snelheden voor het genereren van een antwoord.','',
        'Per herhaling zijn 48 × 248320 = 11919360 FP32-logits gecontroleerd.',
        'Top-1 telt de posities met een ander meest waarschijnlijk token.',
        'De maximale afwijking is een absoluut verschil in logits.']
    for name,title in [('joint','Attention per batch'),('split','Attention per afzonderlijke positie')]:
        lines+=['',title,'','Context  Variant  Breedte       ms     Afwijkend   Top-1  Maximaal']
        for d in (8192,16384):
            for m,c in [('serial',1),('native',2),('joint',2),('mixed',2),('native',4),('joint',4),('mixed',4)]:
                ms,diff,top,err=data[name][d,m,c]
                lines.append(f"{d//1024:>2}K      {m:<7}    {c:>2}   {fmt(ms):>8}  {diff:>12}   {top:>3}   {fmt(err,6):>9}")
    lines+=['','serial is de herstelde referentie met één stap tegelijk. native gebruikt',
            'de standaardmatrixkernels. joint deelt lezingen van Q4_0 en Q6_K met',
            'dezelfde twee deelsommen als bij één token. mixed verwerkt daarnaast',
            'de overige geselecteerde matrixvormen per positie. Zie Methode.txt.']
    write('Verificatie',lines)
if __name__=='__main__':render(all_checks())
