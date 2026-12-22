"""Generate the Dutch tables only after the integrity gates pass."""
from verify42 import *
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
    desc={'stock':'llama.cpp','p41':'Fase 41','weights42':'Gewichten','p42':'Fase 42'}
    res=['FASE 42   |   Qwen3.5-4B Q4_0 op één GTX 1070','',
         'Pure generatie in tokens/s na het eerste token. Drie rondes, twaalf',
         'antwoorden per profiel en context. De API-kolom telt de hele wachttijd mee.',
         'Gewichten gebruikt fase 41 met alleen de gewijzigde matrixkernels.','',
         'Context   Profiel     Generatie      Min      Max   ≥60    API    vs. 41  vs. stock']
    rounds=['FASE 42   |   Drie rondes op dezelfde kaart','',
        'Snelheid in tokens/s. Piektemperatuur in °C, vrij VRAM in MiB.',
        'SM is de piek van overige processen rond de getimede verzoeken.',
        'Vermogen en thermisch geven de gemelde begrenzingsduur in µs.','',
        'Ronde  Profiel       8K      16K    °C   Vrij   SM   Vermogen  Thermisch']
    measurements=['FASE 42   |   Individuele streamingverzoeken','',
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
            res.append(f"{int(d)//1024:>2}K       {label:<12}{fmt(v):>7}   {fmt(min(r)):>6}   {fmt(max(r)):>6}  {q['hits60']:>2}/12 {fmt(q['api']):>6}  {change(v,a['p41'][d]['decode']):>8}  {change(v,a['stock'][d]['decode']):>8}")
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
        ms=1000/a['p42'][d]['decode']
        res.append(f"{int(d)//1024:>2}K   {fmt(ms)} ms per stap. Nog {fmt(ms-1000/60)} ms te besparen.")
    res+=['','Precisie ten opzichte van standaard llama.cpp met dezelfde GGUF','',
        'Alle getimede teksten, stopredenen en tokenaantallen kwamen overeen.',
        'De afzonderlijke controles van de volledige FP32-logits waren bitgelijk.',
        'Aantal gecontroleerde logits per proef voor fase 42','',
        f"  3 × {runs[0]['p42']['scores']} bij de gewone replay",
        f"  {data['first_scores']} bij eerste verwerking en replay",
        f"  {data['edge']['scores']} bij {data['edge']['edits']} bewerkingen",
        f"  {data['branches']['scores']} bij {data['branches']['edits']} wisselingen",
        f"  {192*2*248320} bij de langere antwoorden",'',
        'De proeven overlappen. Dit is geen bewijs voor iedere mogelijke invoer.',
        'De zes afwijkende attentionvarianten zijn uitgesloten van de server.']
    write('Resultaten',res);write('Rondes',rounds);write('Metingen',measurements)
    lines=['FASE 42   |   Geheugenverkeer en gedeelde lezingen','',
        'Q4_0, mediane tijd in µs per matrix. Eén kolom in de server, twee',
        'onafhankelijke kolommen in de afzonderlijke proef. 2×41 voert twee',
        'losse aanroepen uit. Gedeeld gebruikt variant 422 en leest elk blok',
        'eenmaal voor beide kolommen. Het maken van de kopie is niet meegeteld.','',
        'Vorm            Aantal   Fase 41  Fase 42    2×41   Gedeeld  Factor']
    def sumtime(key):return sum(r[key]*r['count'] for r in k['matrices'])
    for r in k['matrices']:
        w,h=r['shape']
        lines.append(f"{str(w)+' × '+str(h):<15} {r['count']:>5}    {fmt(r['old']):>6}    {fmt(r['new']):>6}  {fmt(r['twice']):>7}   {fmt(r['paired']):>6}    {fmt(r['twice']/r['paired'])}×")
    lines+=['',f"Gewogen over de matrixvormen is de factor {fmt(sumtime('twice')/sumtime('paired'))}× voor twee kolommen.",
        f"Bij één kolom bedraagt het berekende verschil {fmt(sumtime('old')-sumtime('new'))} µs per modelstap.",
        'Deze schatting weegt de losse medianen naar aantal matrices. Het is geen',
        'gemeten winst voor een heel antwoord. Het volgende token is bij gewone',
        'generatie nog onbekend wanneer de huidige gewichten worden gelezen.','',
        'Attention per laag in µs met dezelfde 15 splitsingen','',
        'Context    llama.cpp   Fase 41   Fase 42']
    for d,(stock,old,new) in k['attention'].items():
        lines.append(f"{int(d)//1024:>2}K         {fmt(stock):>7}   {fmt(old):>7}   {fmt(new):>7}")
    lines+=['','Bandbreedte van een afzonderlijke CUDA-proef met een buffer van 256 MiB.',
        f"Lezen {fmt(k['band']['read'],1)} GB/s. Kopiëren {fmt(k['band']['copy'],1)} GB/s voor lezen en schrijven samen.",
        'Dit zijn medianen over 31 rondes. De proef meet geen DRAM-tellers van',
        'de server. Caches, tussentensors en synchronisatie veranderen de kosten.','']
    inv=read(root/'src/inventory39.json')['q4']
    weight=0
    for name,count in inv.items():
        t,w,h=map(int,name.split())
        b,n={0:(4,1),2:(18,32),3:(20,32),8:(34,32),13:(176,256)}[t]
        weight+=count*w*h*b//n
    headbytes=248320*2560*210//256
    lines+=[f"Rekenmodel met {fmt(weight/1e6,1)} MB aan laagmatrices en {fmt(headbytes/1e6,1)} MB voor de Q6_K-uitvoer.",
        'Voor K en V tellen we acht lagen, vier KV-koppen, breedte 256 en twee',
        'bytes per waarde. Elke matrix en elk gevuld KV-element telt eenmaal.',
        'We laten recurrente toestanden, conversies en extra lezingen buiten',
        'beschouwing. Het is een schatting van het logische volume bij de start',
        'van een antwoord, geen harde ondergrens voor fysiek geheugenverkeer.','']
    for d in (8192,16384):
        kv=d*8*4*256*2*2
        lines.append(f"{d//1024:>2}K   KV {fmt(kv/1e6,1)} MB    Totaal {fmt((weight+headbytes+kv)/1e9,3)} GB/stap    Bij 60 t/s {fmt((weight+headbytes+kv)*60/1e9,1)} GB/s")
    write('Kernels',lines)
if __name__=='__main__':render(all_checks())
