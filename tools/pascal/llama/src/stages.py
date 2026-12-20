"""Small CUDA event comparison for matched verification widths."""
import os
from pathlib import Path
from kernels import kernel_stats
o=Path(os.environ['O'])
z=kernel_stats(o)
s=['<svg xmlns="http://www.w3.org/2000/svg" width="1250" height="760" viewBox="0 0 1250 760" role="img" aria-labelledby="t"><title id="t">De tijd per laag voor de gezamenlijke verificatie</title><rect width="1250" height="760" fill="#fafbfa"/>']
def label(x,y,t,size=18,bold=400,c='#172e3b',anchor='start'):
    s.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans, sans-serif" font-size="{size}" fill="{c}" font-weight="{bold}">{t}</text>')
def rect(x,y,w,h,c):s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{c}"/>')
label(42,40,'GTX 1070    /    FASE 17    ·    CUDA-TEST PER LAAG    ·    MICROSECONDEN',16,700,'#346579')
label(42,88,'De meeste tijdwinst zit in de gewogen V-som',35,700)
label(42,126,'De balken tonen de tijd voor QK, softmax, de V-som en de laatste optelling bij dezelfde invoer.',19,400,'#465e6c')
colors=['#365978','#ca762f','#07816d','#83729c']
for j,(x,t) in enumerate(zip((42,315,565,810),('QK-product','Softmax','Gewogen V-som','Samenvoeging'))):
    rect(x,158,20,16,colors[j]);label(x+32,174,t,17,600)
for j,L in enumerate((8448,16640)):
    x=42+j*600
    label(x,227,'8K · 8.448 cacheposities' if not j else '16K · 16.640 cacheposities',22,700)
    for n in (2,3):
        y=271+(n-2)*183
        row=next(a for a in z['rates'] if a['length']==L and a['columns']==n)
        label(x,y,'Twee posities' if n==2 else 'Drie posities',18,700)
        for k,m in enumerate((5,18)):
            yy=y+36+44*k;xx=x+95
            label(x,yy+6,'Fase '+str(16+k),17,500)
            for i,v in enumerate(row['stages_us_'+str(m)].values()):
                w=v*.42
                rect(xx,yy-14,w,28,colors[i])
                if w>40:label(xx+w/2,yy+6,str(round(v)),16,700,'#ffffff','middle')
                xx+=w
        label(x,y+124,('Totale tijd van %.0f naar %.0f µs per laag  (−%.1f%%)'%(row['old_us'],row['new_us'],row['time_saved_pct'])).replace('.',','),17,600,'#18634f')
rect(42,627,1166,1,'#c7d6d7')
label(42,665,'De totale tijd is apart gemeten zonder tussenliggende CUDA-events. De losse tijden kunnen daardoor afwijken.',17)
label(42,699,'Dezelfde schaal geldt voor alle balken. Getallen in de balken zijn afgeronde microseconden.',17)
label(42,732,'Deze proef meet alleen attention. De generatiesnelheid van de server staat in Snelheid.svg.',17)
s.append('</svg>')
(o/'Attention.svg').write_text('\n'.join(s)+'\n')
