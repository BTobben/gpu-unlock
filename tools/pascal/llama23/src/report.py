"""Generate tables, examples and a chart from the verified measurements only."""
from pathlib import Path
import os,json
from html import escape
o=Path(os.environ['O'])
m=json.loads((o/'summary.json').read_text())
profiles=m['profiles']
primary=(o/'src/profile.txt').read_text().strip()
assert primary in ('host','gpu')
names={'stock':'llama.cpp','p22':'Fase 22','host':'Fase 23','gpu':'23 kort'}
def nl(v,k=2):return f'{v:.{k}f}'.replace('.',',')
def change(v,b):return f'{(v/b-1)*100:+.1f}%'.replace('.',',')
depths=('8192','16384')
lens=('32','64','128')
text=['Fase 23   |   GTX 1070   |   Qwen3.5-4B Q4_0   |   llama.cpp b13525',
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
'gebruikt de extra GPU-cache en heet in de tabel 23 kort.','']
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
        v=profiles[primary][depth][n]
        text.append('      Fase 23 per verzoek    '+'  '.join(map(nl,v['http_rates'])))
        text.append('      Verschil API t.o.v. llama.cpp '+change(v['http_tps'],profiles['stock'][depth][n]['http_tps'])+' en t.o.v. fase 22 '+change(v['http_tps'],profiles['p22'][depth][n]['http_tps']))
        text.append('')
    text+=['Tijdsbudget voor 50 tokens/s in fase 23, gemiddelden in ms',
           'Uit    Beschikbaar    Eerste tekst    Daarna    Totaal    Marge']
    for n in lens:
        v=profiles[primary][depth][n];target=int(n)*20
        text.append(f"{n:>3}         {target:>5}          {v['mean_ms']:>6.1f}    {v['wall_ms']-v['mean_ms']:>6.1f}    {v['wall_ms']:>6.1f}   {target-v['wall_ms']:>+6.1f}".replace('.',','))
    text+=['']
text+=['Controle van de scores vóór tokenkeuze','-'*58]
for k,v in m['audit'].items():
    tr=v['trace']
    text.append(f"{names[k]:15}   {tr['equal_rows']}/{tr['rows']} rijen bitgelijk    {tr['scores']} scores")
text+=['SHA-256 van de volledige reeks per proef',m['audit']['stock']['trace']['sha256'],'',
       'Snelheidsmetingen op de desktop','Profiel                                Maximum    Min. vrij    Thermische vertraging']
for tag,a in m['diagnostics'].items():
    text.append(f"{tag:38} {a['temp']:2} °C     {a['free']:4} MiB          {a['thermal_us']} µs")
(o/'Metingen.txt').write_text('\n'.join(text)+'\n')
out=['Antwoorden op de vaste chatvragen, afgekapt op de vermelde tokenlimiet.','']
for s in (o/f'raw/q4-p23-chat-{primary}-sse-clean.jsonl').read_text().splitlines():
    r=json.loads(s)
    out+=[str(r['depth'])+'  |  '+r['name']+'  |  '+str(r['limit'])+' tokens',r['text'],'']
(o/'Antwoorden.txt').write_text('\n'.join(out)+'\n')
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="754" viewBox="0 0 1060 754" font-family="DejaVu Sans,sans-serif" fill="#192d3b">','<rect width="1060" height="754" fill="#f7fafb"/>']
def label(x,y,t,size=16,weight=400,fill='#192d3b',align='start'):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" font-weight="{weight}" fill="{fill}">{escape(t)}</text>')
def bar(x,y,w,h,c):svg.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="2" fill="{c}"/>')
colors={'stock':'#697e95','p22':'#355583','host':'#16796c','gpu':'#954417'}
label(42,48,'Hoe snel verschijnt de eerste tekst?',31,700)
label(42,79,'Qwen3.5-4B Q4_0    /    GTX 1070    /    lokale chat-API met ingelezen achtergrond',17)
for j,(key,c) in enumerate(colors.items()):
    x=42+j*172;bar(x,103,23,12,c);label(x+32,115,names[key])
label(42,163,'Eerste tekst bij 32 en 64 tokens',21,700)
label(535,163,'Het volledige antwoord',22,700)
label(42,192,'Mediaan van vier verzoeken in ms  ·  lager is beter',16)
label(535,192,'Tokens/s  ·  hoger is beter',16)
for j,d in enumerate(depths):
    y=232+231*j
    label(42,y,str(int(d)//1024)+'K',19,700)
    label(535,y,str(int(d)//1024)+'K',19,700)
    for i,(k,c) in enumerate(colors.items()):
        a=profiles[k][d]['short']['median_ms'];w=a*.76
        bar(42,y+16+i*43,w,25,c)
        label(51+w,y+35+i*43,nl(a,0)+' ms',16,700,c)
    svg.append(f'<path d="M922 {y+5} v189" stroke="#b04624" stroke-dasharray="4 4"/>')
    label(922,y-4,'50',14,700,'#b04624','middle')
    for b,n in enumerate(lens):
        top=y+11+b*63
        label(535,top+29,n,16,600)
        for i,(k,c) in enumerate(colors.items()):
            w=profiles[k][d][n]['http_tps']*6.6;h=top+14*i
            bar(592,h,w,10,c)
            bar(595+w,h-1,47,13,'#f7fafb')
            label(598+w,h+10,nl(w/6.6),12,700,c)
label(42,700,'23 kort gebruikt de extra GPU-cache. Rechts staat de antwoordlengte in tokens.',16)
label(42,727,'De rode lijn markeert het doel van 50 tokens/s, inclusief de tijd tot het eerste tekstfragment.',16)
(o/'Snelheid.svg').write_text('\n'.join(svg+['</svg>'])+'\n')
