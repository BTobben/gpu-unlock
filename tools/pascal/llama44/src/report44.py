"""Rebuild the release tables from one independent set of measurements."""
from verify44 import *
runs,groups,joint_data=all_checks()
def fmt(x):return f'{x:.2f}'.replace('.',',')
def save(name,lines):(root/(name+'.txt')).write_text('\n'.join(lines)+'\n')
names={'stock':'llama.cpp','p41':'Fase 41','p43':'Fase 43','p44':'Fase 44'}
a=['GTX 1070   |   Qwen3.5-4B Q4_0   |   Eén afsluitende meetronde','',
   'Pure generatie telt vanaf het tweede token. API omvat ook de wachttijd',
   'tot het eerste token. Beide snelheden zijn gewogen in tokens per seconde.',
   'Het bereik geeft het traagste en snelste van vier antwoorden weer.','']
for d in DEPTHS:
    a.extend([f'{d} invoertokens','Profiel      Generatie       Bereik       ≥60     API    Server MiB'])
    for p,r in runs.items():
        v=r[str(d)]
        a.append(f"{names[p]:12} {fmt(v['decode']):>7}    {fmt(min(v['individual']))}–{fmt(max(v['individual']))}     {v['hits60']}/4   {fmt(v['api']):>5}    {str(v['server_mib']):>7}")
    a.append('Verschil fase 44 in pure generatie tegenover '+', '.join(names[p]+' '+fmt(100*(runs['p44'][str(d)]['decode']/runs[p][str(d)]['decode']-1))+'%' for p in ('stock','p41','p43'))+'.')
    a.append('')
a.extend(['Alle 14 antwoorden per profiel kwamen overeen met de referentie,',
          f"plus alle {runs['p44']['scores']:,} FP32-scores per profiel in zes aparte controles.".replace(',','.'),
          'De lokale API doorstond de tests met en zonder geldige sleutel,',
          'streaming, gewone completions, gewijzigde context en sampling.','',
          'Profiel     Piek °C  Vrij ≥ MiB    Externe GPU gemiddeld / piek    Thermische rem µs'])
for p,r in runs.items():
    ext=r['external']
    a.append(f"{names[p]:12} {r['peak']:5}  {r['min_free']:10}            {fmt(ext['mean_sm'])}% / {ext['sm']}%                  {r['thermal_us']}")
a.extend(['','Servergeheugen is de hoogste waargenomen waarde tijdens de getimede antwoorden.',
          'Temperatuur en minimaal vrij geheugen gelden voor de hele betreffende serverrun.',
          'Achtergrondbelasting is een steekproef van andere processen tijdens de metingen.',
          'Kleine verschillen tussen de profielen zijn bij één ronde geen bewijs van winst.'])
save('Resultaten',a)
a=['Eerste gemeten afwijking per laag tegenover één token per stap','',
   'Posities tellen vanaf nul. Per laag komt het vroegste token eerst,',
   'daarna de eerste waarneming in de berekeningsvolgorde. Een streep',
   'betekent dat alle gecontroleerde tussenwaarden in de laag gelijk waren.',
   'Latere afwijkingen kunnen voortkomen uit eerdere lagen. De hexwaarden',
   'zijn 32-bits woorden. De volledige tabel staat in trace/layers.csv.']
for (d,m,c),(bad,first,diff,top) in groups.items():
    a.extend(['',f"{d} tokens, breedte {c}, "+['','llama.cpp batch','fase 43 gemengd','fase 44'][m],
              f"Eerste logitafwijking op positie {first if diff else '–'}, {diff} verschillende scores en {top} andere topkeuzes.",
              'Laag   Positie   Meetpunt                      Index     Serieel   Samen'])
    for l in range(32):
        row=min((r for r in bad if r['key'].startswith(f'{l}/')),key=lambda r:(int(r['first']),int(r['order'])),default=None)
        a.append(f"{l:4}   "+(f"{row['first']:>7}   {row['key'].split('/')[1]:30}{row['index']:>7}     {row['expected']}  {row['actual']}" if row else '      –'))
save('Lagen',a)
a=['Gezamenlijke verificatie   |   Bekende tokens uit een seriële generatie','',
   'De gemeten snelheid geeft aan hoeveel bekende posities per seconde',
   'het model controleert. Voorspelling, afwijzing en herstel ontbreken.',
   'Deze proef telt daarom niet mee voor het doel van 60 gegenereerde tokens/s.','',
   'Context   Breedte   Tijd ms   Posities/s    Afwijkende logits    Gelijke eindtoestand (bytes)']
for r in joint_data:
    ms=float(r['ms'])
    a.append(f"{r['depth']:>7}   {r['cols']:>7}   {fmt(ms):>7}   {fmt(48000/ms):>10}   {r['different']:>18}    {r['state_bytes']:>26}")
a+=['','Elk geval omvat 48 posities met 248.320 scores. De verwerking van',
    'de prompt en het uitlezen en vergelijken van de uiteindelijke toestand',
    'vallen buiten deze tijd. De eindtoestand is de door llama.cpp opgeslagen',
    'toestand van de reeks, inclusief de KV-cache en recurrente gegevens.',
    'De aparte laagmeting gebruikt 552 meetpunten per positie en per variant.']
save('Verificatie',a)
