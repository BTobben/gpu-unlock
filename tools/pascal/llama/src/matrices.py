from pathlib import Path
import statistics,json,os
o=Path(os.environ['O'])
m=(o/'checks'/'matrix.txt').read_text().splitlines()[1:]
sets={}
total=0
for row in m:
 if row.startswith('restored'):continue
 k,r,n,sz,x,y,e=row.split()
 total+=int(e)
 sets.setdefault((int(k),int(r)),[]).append((float(x),float(y)))
out=['GTX 1070    |    Losse CUDA-matrixproef','=========================================','',
 'Per kolomgroep staan de tijden in microseconden voor dezelfde uitvoer.',
 'Links staat steeds de seriële testkernel, rechts de fase 15-kernel.',
 'De tijden zijn medianen uit negen metingen met CUDA-events.','',
 '                              Eén kolom          Twee kolommen         Drie kolommen',
 'Type     Invoer → rijen     serie    fase 15     serie    fase 15     serie    fase 15']
for (k,r),pairs in sets.items():
 out.append(f"{'Q4_0' if r!=152064 else 'Q6_K':7}{k:7} → {r:6}"+''.join(f'{x:10.2f}{y:10.2f}' for x,y in pairs).replace('.',','))
out.extend(['','Een enkele kolom bepaalt de snelheid bij gewone generatie. De twee of drie',
 'kolommen worden gebruikt bij gezamenlijke controle van voorstellen. De',
 'verhouding tussen de tijden is per matrixvorm weergegeven in controle.json.',
 f'Alle {total:,} uitvoerwaarden waren bitgelijk aan de testreferentie.'.replace(',','.'),
 'Vier Q4_0-matrices zijn hersteld. De Q6_K-matrix bleef in originele volgorde.','',
 'De test gebruikt synthetische gewichten en invoer. De seriële testkernel',
 'volgt de oorspronkelijke DP4A-formule. Dit is geen rechtstreekse meting',
 'van de complete llama.cpp-server. Zie Resultaten.txt voor die vergelijking.'])
(o/'Matrices.txt').write_text('\n'.join(out)+'\n')
print('\n'.join(out[:14]))
print(total)
for n in range(3):print(n+1,statistics.median(v[n][0]/v[n][1] for v in sets.values()))
