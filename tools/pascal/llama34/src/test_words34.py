"""Cross-check every output token with a separate unmodified b13525 process."""
import sys,hashlib,struct,json,os,subprocess,re
from pathlib import Path
src=Path(__file__).resolve().parent
model=Path('weights')/json.loads((src/'modern.json').read_text())[sys.argv[1]]['name']
raw='\n'.join(x[9:] for x in Path('corpus/prefix.conllu').read_text().splitlines() if x.startswith('# text = '))
cases=['','a','\n\n','<|im_start|>user\nSpaties  en\t tabs!\n\nGeen einde… café café — 0.123 4567!<|im_end|>\n',raw,raw[:32000],raw[:31998]+'?']
for base in ('abcXYZ ',' 🌍\r\n café 中文. ', 'किताब örnek العربية', 'a\u0301\u0302', "we're!n't\t", '9.001\n', '   ,... ', '日本語', ' \n\t'):
    prefix=base*1300+'1234'
    for tail in (' abc','\u0301', 'éclair\n','𝟙🫖',"'ve",'<|im_end|>!?','0123456789','\t. ☂️'):
        cases.append(prefix+tail+' hello!'*160)
    cases.extend([prefix[:-1]+'9\r\n'+'xy '*400,prefix[:-5]+'Hello!','x'+prefix])
cases.extend([raw[:n]+'☀' for n in (29000,29500,31888,59999,60001,59999,2250,185000)])
cases+=[''.join(['abc123!  caféè́ 月	🚜🙂  ', 'שלום עולם  ', 'Abc...\r\n', '00.100.200', 'ñßİ']*i) for i in [1,3,7,9,21,31,44,65,123]]
buf=b''.join(struct.pack('<I',len(b))+b for b in (s.encode() for s in cases))
def run(plugin=None):
    env=dict(os.environ);env.pop('LD_PRELOAD',None)
    if plugin:env['LD_PRELOAD']=str(Path(plugin).resolve())
    p=subprocess.run(['./tokenize22',model],env=env,input=buf,capture_output=True,check=True)
    stats=re.findall(rb'P22 tokenizer hits=(\d+) misses=(\d+)',p.stderr)
    if plugin:assert stats and min(map(int,stats[-1]))>0
    values=[];pos=0
    for _ in cases:
        n=struct.unpack_from('<I',p.stdout,pos)[0];pos+=4
        values.append(p.stdout[pos:pos+n*4]);pos+=n*4
    assert pos==len(p.stdout)
    return values,stats
ref,_=run()
got,stats=run('words34.so')
for i,(a,b) in enumerate(zip(ref,got,strict=True)):
    assert a==b,(i,len(a),len(b))
print(sys.argv[1],'cases',len(cases),'token IDs',sum(len(x)//4 for x in ref),'exact',hashlib.sha256(b''.join(got)).hexdigest())
print('word hits %s misses %s'%tuple(x.decode() for x in stats[-1]))
