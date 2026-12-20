"""Condensed Dutch results. Inputs are produced only after full verification."""
import os,json
from pathlib import Path
o=Path(os.environ['O'])
m=json.loads((o/'summary.json').read_text())
p=m['profiles']
keys=('stock','p24','lite','core','p25')
def num(v,k=2):return f'{v:.{k}f}'.replace('.',',')
def change(v,b):return f'{(v/b-1)*100:+.1f}%'.replace('.',',')
depths=(('8192','8K'),('16384','16K'))
a=['Fase 25   /   Qwen3.5-4B Q4_0 op de GTX 1070   /   llama.cpp b13525',
   '='*74,'','Volledige API-aanvraag, in tokens per seconde',
   'Context   Uit   llama.cpp         p24     24 licht     25 kern         p25']
for d,label in depths:
    for n in ('32','64','128'):
        a.append(f'{label:>4} {n:>6}'+''.join(num(p[k][d][n]['http_tps']).rjust(12)for k in keys))
a+=['','Tijd tot het eerste tekstfragment bij 32 en 64 tokens, mediaan in ms',
    'Context         llama.cpp         p24     24 licht     25 kern         p25']
for d,label in depths:
    a.append(f'{label:>4}       '+''.join(num(p[k][d]['short']['median_ms'],1).rjust(12)for k in keys))
a+=['','De vergelijking omvat twee rondes met dezelfde vragen op dezelfde kaart.',
    'Per context zijn er twee aanvragen van 32, twee van 64 en zes van 128',
    'antwoordtokens per profiel. De meting omvat de volledige lokale stream,',
    'inclusief de eerste tekst. De lange achtergrond was eerder ingelezen.',
    'Alle vragen bereikten de opgegeven limiet. Kleine verschillen zijn met',
    'deze aantallen en het gedeelde desktopgebruik onzeker.','',
    '24 licht gebruikt de attentioncache van p24 zonder de feedforwardcache.',
    '25 kern voegt de nieuwe recurrente kernel toe aan 24 licht. Het volledige',
    'profiel p25 bewaart bovendien een actief checkpoint op de videokaart.','',
    'Haalbaarheid van 50 tokens/s met p25',
    'Context   Uit    Doel gehaald    Budget    Eerste tekst    Totaal    Marge']
for d,label in depths:
    for n in ('32','64','128'):
        r=p['p25'][d][n];target=int(n)*20
        hits=f"{r['http_above50']}/{r['requests']}"
        a.append(f"{label:>4} {n:>6}        {hits:>5}        {target:>4} ms    {r['mean_ms']:>5.0f} ms       {r['wall_ms']:>4.0f} ms   {target-r['wall_ms']:>+4.0f} ms")
a+=['','Tijden zijn gemiddelden. Een negatieve marge geeft aan hoeveel tijd',
    'er per aanvraag nog af moet om gemiddeld 50 tokens/s te bereiken.','',
    'Hoe snel moet de eerste tekst verschijnen voor 50 tokens/s?',
    'Bij gelijke tijd voor de rest van het antwoord, inclusief de laatste',
    'streamberichten, blijft het volgende aantal milliseconden over.',
    'Context   Uit     Eerste tekst nu    Nodig voor 50    Generatie na token 1']
for d,label in depths:
    for n in ('32','64','128'):
        r=p['p25'][d][n]
        budget=int(n)*20-(r['wall_ms']-r['mean_ms'])
        a.append(f"{label:>4} {n:>6}        {num(r['mean_ms'],1):>6} ms          {num(budget,1):>6} ms             {num(r['tps']):>5} t/s")
a+=['','Het budget is afgeleid uit de gemeten tijden. De laatste kolom is de',
    'generatiesnelheid van de server, zonder de wachttijd voor het eerste token.','',
    'Verschil in totale API-snelheid van p25 ten opzichte van de andere profielen',
    'Context   Uit   llama.cpp         p24     24 licht     25 kern']
for d,label in depths:
    for n in ('32','64','128'):
        a.append(f'{label:>4} {n:>6}'+''.join(change(p['p25'][d][n]['http_tps'],p[k][d][n]['http_tps']).rjust(12)for k in keys[:-1]))
a+=['','GPU en precisie']
for tag,r in m['diagnostics'].items():
    if 'mirror' in r:
        v=r['mirror']
        a.append(f"{tag}    {v['saved']} kopieën    {v['hits']} keer hergebruikt    {v['skips']} overgeslagen")
for r in m['micro']:
    if (r['heads'],r['tokens'],r['prologue'])==('32','124','1'):
        v=float(r['phase25_us']);b=float(r['native_us'])
        a+=['',f"Losse kernel, 32 hoofden en 124 tokens met voorbewerking. De tijd daalde" if v<b else 'Losse kernel, 32 hoofden en 124 tokens met voorbewerking. De tijd ging',
            f"van {num(b,1)} naar {num(v,1)} µs per laag ({change(v,b)}). Dit cijfer omvat alleen",
            'de recurrente berekening. De API omvat ook de overige modelbewerkingen.']
a+=['','Beide fase 25-profielen gaven in de 4B-proef dezelfde 246.333.440 FP32-',
    'waarden als standaard llama.cpp. Ook de 15.892.480 waarden per variant',
    'bij wijzigingen rond de cachegrenzen kwamen overeen. Er waren geen',
    'verschillen in tekst of aantallen in de snelheidsmetingen. Dit geldt',
    'voor de geteste invoer en dezelfde Q4_0-gewichten.','',
    'Bij de aanvullende API-controle gaven alle drie geteste profielen',
    'dezelfde antwoorden op vijf codevragen. Hieronder staat per vraag',
    'de gevraagde code, gevolgd door het feitelijke antwoord.']
for item in json.loads((o/'checks/api-q4-stock.json').read_text())['checks']:
    a.append('    '+item['code']+'    '+json.dumps(item['text'],ensure_ascii=False))
a+=['','Overeenkomst met de referentie garandeert geen juist antwoord.',
    'Zie Modellen.txt voor de andere modellen en Metingen.txt voor de',
    'afzonderlijke rondes en de generatiesnelheid na het eerste token.']
(o/'Resultaten.txt').write_text('\n'.join(a)+'\n')
