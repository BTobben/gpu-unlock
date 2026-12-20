"""Readable transcript of the fixed tests. All reference values are from facts.json."""
from pathlib import Path
import os,json
o=Path(os.environ['O'])
names={'stock':'Standaard llama.cpp','fase11':'Fase 11','fase12-dense-ungated':'Alleen KV-mix','fase12-dense':'Dense','fase12-balanced':'Balanced','fase12-fast':'Fast','fase12-focus':'Focus'}
data={p.stem:[json.loads(s) for s in p.read_text().splitlines()] for p in (o/'raw').glob('*.jsonl')}
for f in sorted((o/'repeat').glob('*.jsonl')):
    names[f.stem]=names[f.stem[:-7]]+' (herhaling)'
    data[f.stem]=[json.loads(line) for line in f.read_text().splitlines()]
questions=json.loads((Path(__file__).parent/'questions.json').read_text())
out=['GTX 1070 • fase 12 • antwoorden per opdracht','===========================================','',
'De schrijfproeven eindigen op de tokenlimiet. Een afgebroken laatste woord',
'is dus geen bewijs van een taalfout. De teksten hieronder zijn onbewerkt.',
'De labels goed en fout slaan alleen op de afzonderlijke controlevragen.','']
for d in [8192,16384]:
    out.extend([f'Invoer van {d} tokens','==========================',''])
    for item in [x for x in data['stock'] if x['depth']==d and x['name']=='qa']:
        out.extend([item['query'],'Verwacht antwoord   '+item['expected']])
        for tag,title in names.items():
            if tag in data:
                r=next(z for z in data[tag] if z['depth']==d and z.get('query')==item['query'])
                out.append(f"{title:<34} {('goed' if r['ok'] else 'fout'):<7} "+r['text'].replace('\n',' / '))
        out.append('')
    for key in ['nl','verhaal','brief']:
        out.extend([questions[key],''])
        for tag,title in names.items():
            if tag in data:
                r=next(z for z in data[tag] if z['depth']==d and z['name']==key)
                out.extend([title,'-'*len(title),r['text'],''])
out+=['Aanvullende vragen bij 16K','==========================','']
for tag,title in names.items():
    if tag not in data:continue
    for z in data[tag]:
        if z['name']=='extra':out.extend([title,z['query'],'Verwacht antwoord   '+z['expected'],'Modelantwoord       '+z['text'],''])
(o/'Antwoorden.txt').write_text('\n'.join(out)+'\n')
