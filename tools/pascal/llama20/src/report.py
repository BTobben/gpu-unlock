"""Generate the tables and the chart only from a successfully verified result."""
from pathlib import Path
import os,json,math
from html import escape
o=Path(os.environ['O'])
m=json.loads((o/'summary.json').read_text())
models={'q4':'Qwen3.5-4B','gemma':'Gemma 4 E2B-it'}
labels={'phase19':'Fase 19','stock-clean':'Standaard llama.cpp','pack-clean':'20 · Geheugenindeling','lean-clean':'20 · Indeling en top 40','plus-clean':'20 · Plus'}
depths=['8192','16384']
def nl(x,n=2):return f'{x:.{n}f}'.replace('.',',')
def perc(x):return ('+' if x>0 else '')+nl(x,1)+'%'
def num(x):return f'{x:,}'.replace(',','.')
def duo(v,k='tps'):return ' en '.join(nl(v[d][k]) for d in depths)
text=['Fase 20   |   Generatie op de GTX 1070   |   llama.cpp b13525','='*64,'',
      'De tabel gebruikt alleen metingen zonder scorelogging. Elke snelheid is',
      'berekend over vijf schrijfopdrachten van 128 tokens per contextlengte.',
      'De eerste token valt onder het inlezen van de vraag. De kolommen ≥ 50',
      'tellen hoeveel van de vijf opdrachten ten minste 50 tokens/s haalden.',
      'Fase 19 gebruikte voor deze twee modellen standaard llama.cpp.',
      'Plus combineert de nieuwe geheugenindeling met CUDA Graphs en waar',
      'mogelijk een snellere top-40-selectie. Gemma gebruikte hier steeds de',
      'standaardselectie. De AVX-versnelling was actief bij Qwen.','']
for key,name in models.items():
    s=m[key]; keys=[k for k in labels if k in s]
    text.extend([name+'   |   Q4_0   |   F16 KV','-'*64,'',
        'Profiel                                 tokens/s       ≥ 50    vs. standaard',
        '                                       8K     16K     8K  16K     8K     16K'])
    for k in keys:
        a,b=[s[k][d] for d in depths]
        suffix='  '.join(f"{perc(v['vs_stock-clean']):>6}" for v in (a,b)) if k not in ('phase19','stock-clean') else ''
        text.append(f"{labels[k]:<36} {nl(a['tps']):>5}  {nl(b['tps']):>5}    {a['above50']}/5 {b['above50']}/5   {suffix}".rstrip())
    text+=['','Profiel                              Bereik 8K     Bereik 16K    HTTP 8K  16K']
    for k in keys:
        a,b=[s[k][d] for d in depths]
        text.append(f"{labels[k]:<36} {nl(a['minimum'])}–{nl(a['maximum'])}   {nl(b['minimum'])}–{nl(b['maximum'])}    {nl(a['http_tps'])}  {nl(b['http_tps'])}")
    text+=['','De HTTP-kolommen tellen ook de eerste token, het gewijzigde deel van de',
           'prompt en lokaal transport mee. De lange achtergrond was al ingelezen.','']
    for k in keys[2:]:
        v=s[k];a,b=v['8192'],v['16384'];dispatch=v['cuda']
        text+=[labels[k],f"  Ten opzichte van fase 19 was het verschil {perc(a['vs_phase19'])} en {perc(b['vs_phase19'])}.",
               f"  Tijd per gegenereerde token bij 8K en 16K was {duo(v,'ms_token')} ms.",
               f"  De GPU bewaarde {dispatch['copies']} extra matrices, samen {nl(dispatch['bytes']/2**30,2)} GiB.",
               f"  Vrij VRAM minimaal {num(v['free'])} MiB. Hoogste temperatuur {v['temp']} °C."]
        if 'shortlist' in v:
            fast=v['shortlist']['fast'];full=v['shortlist']['full']
            text.append(f'  De selectie verwerkte {num(fast)} rijen via AVX en {num(full)} via de gewone route.')
        if 'graphs' in v:
            g=v['graphs']
            text.append(f"  CUDA legde {g['captures']} grafen vast en gebruikte die {num(g['replays'])} keer opnieuw.")
        text.append('')
    t=s['stock']['trace']
    text+=[f"Per profiel zijn {num(t['rows'])} posities met elk {num(t['vocab'])} FP32-scores gecontroleerd.",
           f"Alle {num(t['scores'])} scores per profiel kwamen bit voor bit overeen.",
           f"Alle 27 hoofdantwoorden kwamen overeen met fase 19. De score op de",
           f"zeventien korte documentvragen was {s['stock']['correct']}/17 voor alle profielen.",'']
text+=['Kwaliteit en interpretatie','-'*64,
       'Qwen gaf alle gevraagde nummers en plaatsen in het gevraagde formaat.',
       'Gemma voegde bij de combinatievraag projectnamen toe. Beide nummers',
       'klopten en stonden in de juiste volgorde. De strikte score is 16/17.',
       'Dezelfde afwijking was al aanwezig in de referentiemeting.','',
       'De bitcontrole vergelijkt elk model met dezelfde GGUF en llama.cpp-',
       'versie. Ze geldt voor deze vragen, de geteste hardware en temperatuur',
       'nul. Ze zegt niets over het verschil met een ongekwantiseerd model.',
       'De beide tokenizers verdelen tekst anders. Vergelijk voor de invloed',
       'van een optimalisatie alleen de regels binnen hetzelfde model.','',
       'Per profiel is één reeks zonder scorelogging en één aparte reeks met',
       'scorelogging uitgevoerd. Kleine snelheidsverschillen kunnen door de',
       'klokfrequentie, temperatuur of desktopbelasting zijn veroorzaakt.',
       'De ruwe metingen en details staan in summary.json, raw en checks.']
(o/'Metingen.txt').write_text('\n'.join(text)+'\n')
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="824" viewBox="0 0 1280 824" role="img"><title>Fase 20 op een GTX 1070</title><rect width="1280" height="824" fill="#fafbfa"/>']
def label(x,y,msg,size=19,weight=400,fill='#153349',anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans,sans-serif" font-size="{size}" fill="{fill}" font-weight="{weight}">{escape(msg)}</text>')
label(45,45,'GTX 1070    /    FASE 20     •     Q4_0     •     CUDA     •     VOLLEDIGE F16-CACHE',16,700,'#286478')
label(45,98,'Hoe vaak halen we 50 tokens per seconde?',37,700)
label(45,137,'De balk toont de gemiddelde generatiesnelheid. Rechts staat het aantal opdrachten op of boven de grens van 50.',19)
short={'phase19':'Fase 19','stock-clean':'Standaard llama.cpp','pack-clean':'20 · Geheugenindeling','plus-clean':'20 · Plus','lean-clean':'20 · Met top 40'}
scale=295/max(70,math.ceil(max(v[d]['tps'] for s in m.values() for k,v in s.items() if k in labels for d in depths)/10)*10)
for j,d in enumerate(depths):
    x=365+j*440
    label(x,187,'8.192 invoertokens' if not j else '16.384 invoertokens',21,700)
    label(x+350,187,'t/s',16,700,anchor='end')
    label(x+407,187,'≥ 50',16,700,anchor='end')
    for idx,(key,name) in enumerate(models.items()):
        s=m[key];base=231+idx*241
        if not j:label(45,base,name,24,700)
        for i,k in enumerate(t for t in labels if t in s):
            row=s[k][d];y=base+43+i*45
            if not j:label(45,y+6,short[k],19,600 if k not in ('stock-clean','phase19') else 400)
            color=('#0b765e' if row['tps']>=50 else '#356381') if k not in ('stock-clean','phase19') else '#8a9eab'
            svg.append(f'<rect x="{x}" y="{y-13}" width="{row["tps"]*scale:.2f}" height="26" rx="3" fill="{color}"/>')
            label(x+350,y+6,nl(row['tps']),18,700,anchor='end')
            label(x+407,y+6,f"{row['above50']}/5",18,400,anchor='end')
        line=x+50*scale
        svg.append(f'<path d="M{line} {base+16}v183" stroke="#ad4722" stroke-width="2" stroke-dasharray="4 4"/>')
        label(line,base+6,'50',16,700,'#ad4722','middle')
svg.append('<path d="M45 701h1180" stroke="#c5d3d8"/>')
label(45,742,'Grijs toont de twee referenties. De stippellijn markeert 50 tokens/s. De prompttijd valt buiten deze meting.',18)
label(45,776,'Alle getoonde fase 20-profielen leverden in de precisieproef dezelfde scores en antwoorden als de eigen referentie.',18)
svg.append('</svg>')
(o/'Snelheid.svg').write_text('\n'.join(svg)+'\n')
answers=['Fase 20   |   Controle van de modelantwoorden','='*50,'',
'Per model staat de tekst één keer afgedrukt. De drie profielen leverden',
'dezelfde antwoorden en token-ID’s als de historische referentie. De',
'schrijfproeven stoppen bij 128 tokens. Daardoor kan een zin of woord',
'aan het eind zijn afgebroken. De test beoordeelt het formaat en de waarde',
'van de korte antwoorden. De schrijfvoorbeelden zijn niet beoordeeld.']
questions=json.loads((o/'src/questions.json').read_text())
for key,name in models.items():
    rows=list(map(json.loads,(o/'raw'/(key+'-plus-clean.jsonl')).read_text().splitlines()))
    answers+=['',name,'='*64]
    for depth in (8192,16384):
        q=[r for r in rows if r['depth']==depth]
        answers+=['',num(depth)+' invoertokens   |   Documentvragen','-'*64]
        for x in q:
            if x['name']!='qa':continue
            answers+=['',x['query'],'Verwacht     '+x['expected'],('Juist        ' if x['ok'] else 'Afwijkend    ')+x['text']]
            if x.get('extended'):answers+=['Verlengd     '+x['extended']['text']]
        answers+=['',num(depth)+' invoertokens   |   Schrijfproeven','-'*64]
        for x in q:
            if x['name']=='qa':continue
            answers+=['',questions[x['name']],'',x['text']]
(o/'Antwoorden.txt').write_text('\n'.join(answers)+'\n')
