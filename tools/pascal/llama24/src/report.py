"""Generate tables, examples and a chart from the verified measurements only."""
from pathlib import Path
import os,json
from html import escape
o=Path(os.environ['O'])
m=json.loads((o/'summary.json').read_text())
profiles=m['profiles']
primary=(o/'src/profile.txt').read_text().strip()
assert primary=='p24'
names={'stock':'llama.cpp','host':'Fase 23','gpu':'23 kort','p24':'Fase 24','lite':'24 licht'}
def nl(v,k=2):return f'{v:.{k}f}'.replace('.',',')
def change(v,b):return f'{(v/b-1)*100:+.1f}%'.replace('.',',')
depths=('8192','16384')
lens=('32','64','128')
text=['Fase 24   |   GTX 1070   |   Qwen3.5-4B Q4_0   |   llama.cpp b13525',
'='*75,'',
'Alle aanvragen gebruiken de lokale chat-API met streaming en een eerder',
'ingelezen achtergrond. De klok loopt van het maken van de HTTP-aanvraag',
'tot het verwerken van het eindsignaal. TTFT is de tijd tot het eerste',
'niet-lege tekstfragment. Een eerste leeg bericht telt niet mee.',
'API is de som van de antwoordtokens gedeeld door de totale tijd. Gen is',
'de snelheid na het eerste token zoals gemeten door de server.',
'De snelheidsmetingen bevatten geen opslag van scores. Per profiel zijn',
'er twee rondes met per context 1 × 32, 1 × 64 en 3 × 128 antwoordtokens.',
'Fase 23 is het algemene profiel p23. Het aanvullende profiel p23kort',
'gebruikt de feedforwardcache en heet in de tabel 23 kort. Fase 24 voegt',
'aan p23kort de attentioncache toe. 24 licht combineert die cache met p23.',
'De lichte variant is apart gemeten na de andere vier profielen.','']
for depth in depths:
    label=str(int(depth)//1024)+'K'
    text += [label+'   |   Eerste tekst in milliseconden','-'*64,
             'Profiel        Aantal  Mediaan  Gemiddeld    Min    Max   Rondes (mediaan)']
    for k,name in names.items():
        p=profiles[k];a=p[depth]['all']
        t=' / '.join(nl(x[depth]['all']['median_ms'],1) for x in p['rounds'])
        text.append(f"{name:15} {len(a['first_ms']):>4}   {nl(a['median_ms'],1):>6}     {nl(a['mean_ms'],1):>6}  {nl(a['min_ms'],1):>6} {nl(a['max_ms'],1):>6}    {t}")
    text+=['','Alleen korte antwoorden (32 en 64 tokens), vier aanvragen per profiel']
    for k,name in names.items():
        a=profiles[k][depth]['short']
        text.append(f"{name:15} {nl(a['median_ms'],1)} ms    Waarden   "+'  '.join(nl(x,1) for x in a['first_ms']))
    text+=['','Uit   Profiel          TTFT-mediaan   Gen     API     ≥50   Gem. tijd   API per ronde']
    for n in lens:
        for key,name in names.items():
            p=profiles[key];v=p[depth][n]
            rounds=' / '.join(nl(r[depth][n]['http_tps'])for r in p['rounds'])
            text.append(f"{n:>3}   {name:15}  {nl(v['median_ms'],1):>6} ms  {nl(v['tps']):>5}   {nl(v['http_tps']):>5}    {v['http_above50']}/{v['requests']}    {nl(v['wall_ms'],0):>4} ms   {rounds}")
        for name in (primary,'lite'):
            v=profiles[name][depth][n]
            text.append('      '+names[name]+' per verzoek    '+'  '.join(map(nl,v['http_rates'])))
            text.append('      Verschil met llama.cpp '+change(v['http_tps'],profiles['stock'][depth][n]['http_tps'])+
                        ', met p23 '+change(v['http_tps'],profiles['host'][depth][n]['http_tps'])+
                        ' en met p23kort '+change(v['http_tps'],profiles['gpu'][depth][n]['http_tps']))
        text.append('')
    for k in ('p24','lite'):
        text+=['Tijdsbudget voor 50 tokens/s met '+names[k]+', gemiddelden in ms',
               'Uit    Beschikbaar    Eerste tekst    Daarna    Totaal    Marge']
        for n in lens:
            v=profiles[k][depth][n]
            target=int(n)*20
            text.append(f"{n:>3}         {target:>5}          {v['mean_ms']:>6.1f}    {v['wall_ms']-v['mean_ms']:>6.1f}    {v['wall_ms']:>6.1f}   {target-v['wall_ms']:>+6.1f}".replace('.',','))
        text+=['']
    text+=['Verwerking van de 128 invoertokens bij korte antwoorden',
           'Profiel         Prompt (ms)    Eerste tekst (ms)   Generatie (tokens/s)']
    for k,name in names.items():
        d=profiles[k][depth]
        for n in ('32','64'):
            v=d[n]
            text.append(f"{name:10} {n:>3}    {nl(v['prompt_ms'],1):>6}          {nl(v['mean_ms'],1):>6}                  {nl(v['tps']):>5}")
    text+=['']
text+=['Controle van de scores vóór tokenkeuze','-'*58]
for k,v in m['audit'].items():
    tr=v['trace']
    text.append(f"{names[k]:15}   {tr['equal_rows']}/{tr['rows']} rijen bitgelijk    {tr['scores']} scores")
text+=['SHA-256 van de volledige reeks per proef',m['audit']['stock']['trace']['sha256'],'',
       'Snelheidsmetingen op de desktop','Profiel                                Maximum    Min. vrij    Thermische vertraging']
for tag,a in m['diagnostics'].items():
    text.append(f"{tag:38} {a['temp']:2} °C     {a['free']:4} MiB          {a['thermal_us']} µs")
text+=['','GPU-cache per meetronde',
       'Profiel                              Gewichtkopieën   Overgeslagen    Attention 32 / 64']
for tag,a in m['diagnostics'].items():
    if 'cuda' not in a:continue
    ca=a['cuda']
    h=a.get('attention')
    hits=f"{h['matched32']} / {h['matched64']}" if h else '—'
    text.append(f"{tag:37} {nl(ca['bytes']/1048576,1):>7} MiB          {ca['skips']:>2}             {hits}")
text+=['','De omvang betreft de speciale Q4- en Q6-kopieën. Overgeslagen telt',
       'de matrices die via de oorspronkelijke berekening zijn verwerkt.',
       'De hits voor attention tellen per laag en per aanvraag.','',
       'Grensproef met één gewijzigd token per verzoek']
for tag,h in m['boundaries'].items():
    text.append(f"{tag:31} {h['equal_rows']} gelijke rijen, {h['scores']} scores")
(o/'Metingen.txt').write_text('\n'.join(text)+'\n')
out=['Antwoorden op de vaste chatvragen, afgekapt op de vermelde tokenlimiet.','']
for s in (o/f'raw/q4-p24-chat-sse-clean.jsonl').read_text().splitlines():
    r=json.loads(s)
    out+=[str(r['depth'])+'  |  '+r['name']+'  |  '+str(r['limit'])+' tokens',r['text'],'']
(o/'Antwoorden.txt').write_text('\n'.join(out)+'\n')
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="868" viewBox="0 0 1160 868" font-family="DejaVu Sans,sans-serif" fill="#192d3b">','<rect width="1160" height="868" fill="#f7fafb"/>']
def label(x,y,t,size=16,weight=400,fill='#192d3b',align='start'):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" font-weight="{weight}" fill="{fill}">{escape(t)}</text>')
def bar(x,y,w,h,c):svg.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="2" fill="{c}"/>')
colors={'stock':'#708094','host':'#304c7a','gpu':'#826024','p24':'#14685e','lite':'#76457c'}
label(42,52,'Korte antwoorden via de chat-API',32,700)
label(42,84,'Qwen3.5-4B Q4_0     /     GTX 1070     /     Eerder ingelezen achtergrond     /     Streaming via localhost',17)
for j,(key,c) in enumerate(colors.items()):
    x=42+j*202;bar(x,110,23,12,c);label(x+32,122,names[key])
label(42,177,'Tijd tot de eerste tekst',22,700)
label(580,177,'Snelheid van het hele antwoord',22,700)
label(42,204,'Mediaan in ms bij 32 en 64 tokens  ·  lager is beter',16)
label(580,204,'Tokens/s inclusief wachttijd  ·  hoger is beter',16)
for j,d in enumerate(depths):
    y=245+265*j
    label(42,y,str(int(d)//1024)+'K',19,700)
    label(580,y,str(int(d)//1024)+'K',19,700)
    for i,(k,c) in enumerate(colors.items()):
        a=profiles[k][d]['short']['median_ms'];w=a*.83
        bar(42,y+16+i*42,w,25,c)
        label(51+w,y+35+i*42,nl(a,0)+' ms',16,700,c)
    svg.append(f'<path d="M1042 {y+5} v214" stroke="#b04624" stroke-dasharray="4 4"/>')
    label(1042,y-4,'50',14,700,'#b04624','middle')
    for b,n in enumerate(lens):
        top=y+11+b*73
        label(580,top+36,n,16,600)
        for i,(k,c) in enumerate(colors.items()):
            v=profiles[k][d][n]['http_tps'];w=v*8;h=top+13*i
            bar(642,h,w,10,c)
            bar(645+w,h-1,47,13,'#f7fafb')
            label(648+w,h+10,nl(v),12,700,c)
label(42,784,'Links staan vier korte verzoeken per profiel. Rechts staan per profiel twee antwoorden van 32, twee van 64',16)
label(42,808,'en zes van 128 tokens. De stippellijn markeert 50 tokens/s. De lichte variant is apart getest.',16)
label(42,842,'23 kort gebruikt de feedforwardcache. Fase 24 voegt attention toe. 24 licht gebruikt alleen de attentioncache van die twee.',15)
(o/'Snelheid.svg').write_text('\n'.join(svg+['</svg>'])+'\n')
