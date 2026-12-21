"""Generate human-readable summaries exclusively from the validated trial."""
from verify34 import root,read,all_checks
import json,re
data=read(root/'summary.json')
assert data==all_checks()
models,ab=data['models'],data['ablation']
names=dict(q2='Qwen3.5-2B Q4_0',q4='Qwen3.5-4B Q4_0',k4='Qwen3.5-4B Q4_K_M',k5='Qwen3.5-4B Q5_K_M',
           q8='Qwen3.5-4B Q8_0',q9='Qwen3.5-9B Q4_0',gemma='Gemma 4 E2B Q4_0',lfm25='LFM2.5-1.2B Q4_K_M',
           lfm3='LFM3-1.7B Q4_K_M',llama1='Llama 3.2-1B Q4_0',smol3='SmolLM3-3B Q4_0',ministral='Ministral 3-3B Q4_0')
depths=['8192','16384']
def number(v,n=2):return f'{v:.{n}f}'.replace('.',',')
def change(new,old):return f'{(new/old-1)*100:+.1f}%'.replace('.',',')
def count(v):return f'{v:,}'.replace(',','.')
def save(file,lines):
    (root/(file+'.txt')).write_text('\n'.join(lines).rstrip()+'\n')
def fmt(r):return ' / '.join(number(r[d]['api']) for d in depths)
def diff(r,a):return ' / '.join(change(r[d]['api'],a[d]['api']) for d in depths)
def passed(r):return ' / '.join(str(r[d]['hits'])+'/4' for d in depths)
h=['FASE 34    |    GTX 1070    |    Snelheid via de lokale chat-API',
   '', 'Elke cel geeft 8K / 16K. Snelheid in tokens per seconde inclusief tijd tot de eerste tekst.',
   'Per kolom vier verzoeken per lengte, tweemaal 32 en tweemaal 64 tokens met een warme context.',
   'De laatste kolom telt hoeveel afzonderlijke verzoeken ten minste 50 tokens/s haalden.',
   '', 'Qwen3.5-4B Q4_0 met alle oorspronkelijke profielen', '',
   'Profiel                API 8K / 16K      TTFT in ms     ≥50 per lengte']
r=models['q4']
for p,label in [('stock','llama.cpp'),('p32','Fase 32'),('p33','Fase 33'),('p34','Fase 34')]:
    v=r[p];lat=' / '.join(number(v[d]['ttft'],0) for d in depths)
    h.append(f'{label:20} {fmt(v):>15} {lat:>15} {passed(v):>16}')
h+=['','Voor dit bestand gebruikt fase 34 dezelfde modules als fase 32. Het verschil tussen',
    'deze twee runs laat de meetvariatie zien. Beide zijn afzonderlijk uitgevoerd.',
    '', 'Alle twaalf bestanden, met het overdraagbare profiel van fase 33 als extra referentie',
    '', 'Model                   llama.cpp          F33 algemeen          Fase 34          t.o.v. llama.cpp     t.o.v. F33 alg.      ≥50 in F34']
for k,n in names.items():
    r=models[k];v=r['p34'];a=r['stock'];b=r['portable']
    h.append(f'{n:21} {fmt(a):>15}  {fmt(b):>18}  {fmt(v):>16}   {diff(v,a):>17}   {diff(v,b):>16}  {passed(v):>13}')
h+=['','Fase 32 en het volledige profiel van fase 33 ondersteunen alleen q4. De overige',
    'bestanden hebben geen geldige score voor die profielen. Het algemene profiel',
    'van fase 33 heet portable. Alle tijden zijn opnieuw gemeten op dezelfde kaart.',
    '', 'Minimaal 50 tokens/s bij elk van de acht gemeten antwoorden in fase 34']
h+=['  '+n for k,n in names.items() if all(models[k]['p34'][d]['hits']==4 for d in depths)]
h+=['','Metingen.txt bevat de afzonderlijke snelheden. Zie Onderdelen.txt voor de tests',
    'per module en Integriteit.txt voor de controles van de uitvoer.']
save('Resultaten',h)
m=['FASE 34    |    Verzoektijden met een warme context', '',
   'API is het totaal aantal gegenereerde tokens gedeeld door de totale tijd van de verzoeken.',
   '32 en 64 zijn de afzonderlijke antwoordlengtes. TTFT is de mediaan tot de eerste tekst.',
   'Invoer is de gemiddelde verwerkingstijd van het nieuwe deel volgens llama.cpp.',
   'Decode is de servermeting na het eerste token. Tijden in ms en snelheden in tokens/s.',
   'De laatste vier waarden tonen de individuele API-snelheden in de oorspronkelijke volgorde.']
for k,n in names.items():
    m+=['',n+'   ('+k+')','ctx    profiel       API       32       64    TTFT  invoer  decode    nieuwe tokens      32       64       32       64']
    for d in depths:
        for p,y in models[k].items():
            v=y[d];fresh='/'.join(str(i) for i in v['fresh'])
            m.append(f'{int(d)//1024:>2}K    {p:9}'+''.join(f'{number(v[key],prec):>8}' for key,prec in [('api',2),('short',2),('medium',2),('ttft',1),('prompt_ms',1),('decode',2)])+f' {fresh:>16} '+''.join(f'{number(x):>9}' for x in v['rates']))
save('Metingen',m)
lines=['FASE 34    |    Eén onderdeel per keer uitschakelen', '',
       'Deze afzonderlijke runs gebruiken dezelfde API-vragen en dezelfde scorecontrole.',
       'De winst is berekend als de snelheid van de volledige tweede run gedeeld door',
       'die van de variant zonder dat onderdeel, min één. De verschillen zijn niet optelbaar.',
       'Een klein verschil kan door meetspreiding komen.']
labels=dict(full='Volledige herhaling',nograph='Zonder extra CUDA-graphs',nowords='Zonder cache voor woorden',nomat='Zonder matrixindeling',nostate='Zonder extra checkpoints')
for k,t in ab.items():
    lines+=['',names[k],'Variant                       API 8K / 16K      winst met onderdeel    TTFT 8K / 16K (ms)']
    for p,r in t.items():
        delta=diff(t['full'],r) if p!='full' else '—'
        tt=' / '.join(number(r[d]['ttft'],1) for d in depths)
        lines.append(f'{labels[p]:27} {fmt(r):>15} {delta:>22} {tt:>20}')
    lines+=['Hoofdmeting vergeleken met de volledige herhaling    '+diff(models[k]['p34'],t['full'])]
lines+=['','Bij Q4_K_M verandert de matrixproef alleen de Q6_K-uitvoerlaag. De variant zonder',
        'extra checkpoints gebruikt de algemene scheduler van fase 33. De ingebouwde',
        'checkpoints van llama.cpp blijven aan. Bij Llama omvat de matrixproef zowel de',
        'Q4_0-gewichten als de Q6_K-uitvoer. De test zonder extra CUDA-graphs behoudt de',
        'eigen graph-ondersteuning van llama.cpp.', '',
        'Welke modules draaiden tijdens de volledige fase 34-run?', '',
        'Model       Q4_0      Q6_K     Q8_0  extra MiB  skips  grafiek   woorden  attention  GPU-herstel']
for k in names:
    f=models[k]['p34']['dispatch']
    lines.append(f"{k:9} {f['q4']:7} {f['q6']:9} {f['q8']:8} {number(f['packed']/2**20,1):>10} {f['skips']:6} {f['replays']:8} {f['words']:9} {f['attn']:10} {sum(p[3] for p in f['plans']):12}")
lines+=['','De tellers omvatten ook het opwarmen en de controleverzoeken. Een graph kan',
        'meerdere GPU-bewerkingen opnieuw uitvoeren zonder nieuwe aanroep vanaf de CPU.',
        'Extra MiB telt alleen de opnieuw ingedeelde gewichten. Skips telt overgeslagen',
        'kopieën bij beperkte VRAM. Aantallen zijn geen tijdmetingen.']
save('Onderdelen',lines)
e={**data['edges'],**data['transfer']}
w=sum(int(re.search(r'token IDs (\d+)',p.read_text())[1]) for p in sorted((root/'checks').glob('*.words')))
i=['FASE 34    |    Integriteit op de geteste invoer', '',
   count(sum(v['p34']['scores'] for v in models.values()))+' FP32-scores uit de aparte API-controles van fase 34 vergeleken met standaard llama.cpp.',
   count(sum(y['scores'] for y in e.values()))+' extra FP32-scores direct byte voor byte vergeleken in de wijzigingsproeven.',
   count(sum(y['edits'] for y in e.values()))+' wijzigingen in bestaande contexten op elf nieuwe profielen.',
   count(sum(y['loads'] for y in data['edges'].values()))+' herstelde recurrente toestanden gecontroleerd.',
   count(sum(y['verified'] for y in data['edges'].values()))+' afzonderlijke attentionberekeningen gecontroleerd buiten graph-captures.',
   count(sum(y['matrix_floats'] for y in e.values()))+' tussenwaarden van matrixbewerkingen vergeleken met de referentie.',
   count(w)+' identieke token-ID’s in 615 gevallen voor vijf tokenizers.', '',
   'Geen verschillen in de geaccepteerde tests. De uitkomst geldt voor de geteste GGUF,',
   'prompt, context en instellingen. Een gelijk antwoord kan nog steeds onjuist zijn.',
   'De laatste twee kolommen tonen de uitvoer van de zoekvraag, met 6714 als juiste code.', '',
   'Model      API-scores    extra scores   8K en 16K, letterlijk antwoord als JSON']
for k in names:
    v=models[k]['p34']
    i.append(f"{k:9} {count(v['scores']):>11} {count(e[k]['scores']) if k in e else '—':>15}   "+json.dumps([v[d]['answer'] for d in depths],ensure_ascii=False))
i+=['','Alle 38 hoofdprofielen en acht afzonderlijke moduleproeven zijn opnieuw gecontroleerd.',
    'De aantallen op de eerste regel tellen elke fase 34-configuratie eenmaal. De extra',
    'scorevergelijkingen bevatten ook de opwarmstappen van de wijzigingsproeven.',
    'De launcher is voor q2 en llama1 apart getest op authenticatie, chat, streaming,',
    'gewone completions, gewijzigde vragen, sampling, frequentiestraf en JSON-uitvoer.']
save('Integriteit',i)
l=['FASE 34    |    GPU-omstandigheden tijdens de hoofdmetingen', '',
   'Vrij is de laagste vrije VRAM in MiB. Piek is de hoogste temperatuur in °C.',
   'HW en limiet geven de door de driver getelde tijd voor respectievelijk thermische',
   'vertraging en de softwarematige vermogenslimiet in milliseconden. Het zijn verschillen',
   'tussen begin- en eindteller over de volledige proef. De overige drie kolommen geven',
   'de piek per seconde voor andere processen tijdens de tijdmetingen plus één seconde.',
   'De procesmetingen zijn grof. Een streepje in pmon betekent ontbrekende informatie.',
   'Andere desktopbelasting is niet uit te sluiten.', '',
   'Model     profiel    vrij  piek     HW    limiet    SM %    MEM %    VRAM MiB']
for k in names:
    for p,v in models[k].items():
        x=v['external']
        l.append(f"{k:9} {p:9} {v['min_free']:5} {v['peak']:5} {number(v['thermal_us']/1000,1):>6} {number(v['cap_us']/1000,1):>9} {x['sm']:7} {x['mem']:8} {x['fb']:11}")
save('GPU',l)
