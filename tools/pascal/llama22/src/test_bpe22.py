"""Compare complete token-ID lists with b13525, including unicode and template boundaries."""
import json,os,subprocess,hashlib
from pathlib import Path
src=Path(__file__).resolve().parent
models=json.loads((src/'modern.json').read_text())
corpus='\n'.join(line[9:] for line in Path('corpus/prefix.conllu').read_text().splitlines() if line.startswith('# text = '))
cases=['<|im_start|>user\nSpaties  en\t tabs!\n\nGeen einde… café café — 0.123 4567!<|im_end|>\n', '🤖 你好，世界！ مرحبا بالعالم हिन्दी Ελληνικά 한글 🐧\n'*18, corpus[:72000]]
for model,desc in models.items():
    args=[str(Path(os.environ['B'])/'llama-tokenize'),'--no-bos','--ids','--stdin','--offline','-m',str(Path('weights')/desc['name'])]
    for i,case in enumerate(cases):
        def run(new):
            env=dict(os.environ)
            if new:env['LD_PRELOAD']=str(Path('bpe22.so').resolve())
            r=subprocess.run(args,input=case.encode(),env=env,capture_output=True,check=True)
            return json.loads(r.stdout),r.stderr.decode(errors='replace')
        a,_=run(False)
        b,log=run(True)
        assert a==b and a
        line=[s for s in log.splitlines() if 'P22 tokenizer' in s]
        assert line,log[-600:]
        print(model,i,len(a),hashlib.sha256(json.dumps(a).encode()).hexdigest(),line[-1],flush=True)
