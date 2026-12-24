"""Generate one additional Q4_0 width, isolated from the installed backend."""
from pathlib import Path
src=Path('llama/ggml/src/ggml-cuda')
dst=Path('tiles41')
dst.mkdir(exist_ok=True)
for f in src.glob('mmq*.cuh'):
    t=f.read_text()
    if f.name=='mmq-config-pascal-dp4a.cuh':
        line,=[l for l in t.splitlines() if 'CASE(GGML_TYPE_Q4_0,' in l and '128,  64,' in l and 'false, false' in l]
        t=t.replace(line,line+'\n'+line.replace('128,  64,','128,  56,'))
    (dst/f.name).write_text(t)
