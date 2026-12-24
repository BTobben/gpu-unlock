"""Model-specific chat templates, same writing prompts and exact token depths."""
from measure import *
import urllib.request as web,socket,hashlib
tag=sys.argv[1]
key=tag.split('-')[0]
meta=json.loads((src/'modern.json').read_text())[key]
model=Path('models/7B-Q40' if key=='q7' else 'weights')/meta['name']
assert model.stat().st_size==meta['size']
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
root='http://127.0.0.1:'+str(port)
assert '-chat' in tag and key in json.loads((src/"modern.json").read_text())
layers=99
args=[B/'llama-server','--offline','-m',model,'--host','127.0.0.1','--port',str(port),'--alias',key,
      '--no-ui','--cors-origins','localhost','--no-context-shift','-np','1','-c','17408','-ngl',str(layers),
      '-b','128','-ub','128','-t','8','-fa','on','-ctk','f16','-ctv','f16','--cache-ram','0',
      '--ctx-checkpoints','3','--fit','off','--temp','0','--seed','61','--no-warmup','--reasoning','off','--log-verbosity','4']
profile=tag.split('-')[1]
audit=not tag.endswith('-clean')
env=dict(os.environ)
env.pop("P22_NATIVE",None)
env.pop("P31_HOST_ONLY",None)
if '-host-' in tag:env["P31_HOST_ONLY"]="1"
modules=[]
if '-wide-' in tag:
    assert not audit
    modules.append(str(Path('audit33.so').resolve()))
    env['SCORES33']=str(Path(tag+'.f32').resolve())
    Path(tag+'.flag').write_bytes(b'0')
    env['SWITCH33']=str(Path(tag+'.flag').resolve())
elif audit:
    modules.append(str(Path('audit.so').resolve()))
    env['TRACE20']=str(Path(tag+'.f32').resolve())
assert profile in ('nomat','nograph','nowords','nostate','full','stock','p22','p23','p24','p25','p26','p27','p28','p29','p30','p31','p32','p33','portable','p34','p35','p36','port','base','p37','lean37','pack37','mat38','att38','p38','p39','p40','core40','probe41','timed41','tune41','p41','tail41','weights42','p42','p43','p44')
env.pop('P33_NO_PACK',None)
if '-nopack-' in tag:env['P33_NO_PACK']='1'
if profile in ('nomat','nograph','nowords','nostate','full'):
    from ablate34 import ablate
    assert '-wide-' in tag
    modules.extend(str(Path(x+'.so').resolve()) for x in ablate(key,profile))
    env.update(MODE20='new',MODEL20=key)
elif profile=='timed41':
    from profile41 import modules as plugins41
    modules.extend(str(Path(x+'.so').resolve()) for x in ['probe41']+plugins41(key,'p41'))
    env.update(MODE20='new',MODEL20=key)
elif profile in ('p43','p44'):
    assert '-wide-' in tag or tag.endswith(('-fine','-branches'))
    from profile44 import modules as plugins43
    modules.extend(str(Path(x+'.so').resolve()) for x in plugins43(key,profile))
    env.update(MODE20='new',MODEL20=key)
elif profile in ('weights42','p42'):
    assert '-wide-' in tag or tag.endswith(('-fine','-branches'))
    from profile42 import modules as plugins42
    modules.extend(str(Path(x+'.so').resolve()) for x in plugins42(key,profile))
    env.update(MODE20='new',MODEL20=key)
elif profile in ('tail41','p41'):
    assert '-wide-' in tag or tag.endswith(('-fine','-branches'))
    from profile41 import modules as plugins41
    modules.extend(str(Path(x+'.so').resolve()) for x in plugins41(key,profile))
    env.update(MODE20='new',MODEL20=key)
elif profile in ('probe41','tune41'):
    from profile40 import modules as plugins40
    modules.extend(str(Path(x+'.so').resolve()) for x in [profile]+plugins40(key,'p40'))
    env.update(MODE20='new',MODEL20=key)
elif profile in ('core40','p40'):
    assert '-wide-' in tag or tag.endswith(('-fine','-branches'))
    from profile40 import modules as plugins40
    modules.extend(str(Path(x+'.so').resolve()) for x in plugins40(key,profile))
    env.update(MODE20='new',MODEL20=key)
elif profile=='p39':
    assert '-wide-' in tag or tag.endswith('-fine')
    from profile39 import modules as plugins39
    modules.extend(str(Path(x+'.so').resolve()) for x in plugins39(key,profile))
    env.update(MODE20='new',MODEL20=key)
elif profile in ('mat38','att38','p38'):
    assert '-wide-' in tag or tag.endswith('-fine')
    from profile38 import modules as plugins38
    modules.extend(str(Path(x+'.so').resolve()) for x in plugins38(key,profile))
    env.update(MODE20='new',MODEL20=key)
elif profile in ('p37','lean37','pack37'):
    assert '-wide-' in tag or tag.endswith('-fine')
    from profile37 import modules as plugins37
    modules.extend(str(Path(x+'.so').resolve()) for x in plugins37(key,profile))
    env.update(MODE20='new',MODEL20=key)
elif profile in ('p36','port','base'):
    assert '-wide-' in tag or tag.endswith('-fine')
    from profile36 import modules as plugins36
    modules.extend(str(Path(x+'.so').resolve()) for x in plugins36(key,profile))
    env.update(MODE20='new',MODEL20=key)
elif profile in ('p34','p35'):
    assert '-wide-' in tag or tag.endswith('-fine')
    if profile=='p35':from profile35 import modules as plugins34
    else:from profile34 import modules as plugins34
    modules.extend(str(Path(x+'.so').resolve()) for x in plugins34(key))
    env.update(MODE20='new',MODEL20=key)
elif profile=='portable':
    assert '-wide-' in tag
    modules.append(str(Path('common33.so' if key in ('q2','q4','q9','k4','k5','q8') else 'portable33.so').resolve()))
    if key in ('q2','q4','q9','k4','k5','q8'):
        modules.extend(str(Path(x).resolve()) for x in ('bpe23.so','gdn33.so'))
elif profile!='stock':
    version='23' if profile=='p23' else '22'
    libs=['server'+version+'.so','bpe'+version+'.so','extra4.so','q4phase22.so','pick20.so','graphs.so']
    if '-gpu' in tag and profile=='p23':libs.insert(0,'prefix23.so')
    if profile=='p24':libs[:2]=['prefix23.so','attention24.so','server24.so','bpe23.so']
    if profile=='p24' and '-lite' in tag:libs[:2]=['attention24lite.so']
    if profile=='p26':
        assert key=='q4'
        libs=['check26.so' if '-verify' in tag else 'fuse26.so','gdn25.so','server25.so','attention26.so',
              'bpe23.so','extra4.so','q4phase22.so','pick20.so','graphs.so']
        if '-cache' in tag:libs.insert(0,'more26.so' if '-cacheplus' in tag else 'prefix26.so')
    if profile=='p27':
        assert key=='q4'
        libs=['fuse26.so','gdn25.so','server27.so','attention27.so','bpe23.so','extra4.so','q4phase22.so','pick20.so','graphs.so']
        if '-device' in tag:libs[2]='gpu27.so'
    if profile=='p29':
        assert key=='q4'
        libs=['fuse26.so','gdn25.so','server29.so','attention28.so','bpe23.so','extra4.so','q4phase29.so','pick20.so','graphs.so']
        if audit:libs[2]='shadow30.so'
    if profile=='p28':
        assert key=='q4'
        libs=['fuse26.so','gdn25.so','server28.so','attention28.so','bpe23.so','extra4.so','q4phase22.so','pick20.so','graphs.so']
        if '-plain' in tag:libs[3]='attention27.so'
    if profile=='p30':
        assert key=='q4'
        libs=['check30.so' if audit else 'fuse30.so','gdn30.so','server30.so','attention30.so','bpe23.so','extra4.so','q4phase29.so','pick20.so','graphs.so']
    if profile in ('p31','p32','p33'):
        assert key=='q4'
        libs=['check31.so' if audit else 'fuse31.so','gdn31.so','server31.so','attention31.so','bpe23.so','extra4.so','q4phase29.so','pick20.so','graphs.so']
        if profile in ('p32','p33'):
            libs[6]='q4phase32.so'
            libs.insert(3,'decode32.so')
            if profile=='p33':
                libs[:3]=['check33.so' if audit else 'fuse33.so','gdn33.so','server33.so']
                libs[4]='attention33.so'
    if profile=='p25':
        assert key in ('q4','q2')
        server='server24.so' if '-core' in tag else 'server25.so'
        libs=['gdn25.so',server]+(['attention24lite.so','bpe23.so','extra4.so','q4phase22.so','pick20.so','graphs.so'] if key=='q4' else [])
    else:assert key=='q4'
    modules.extend(str(Path(lib).resolve()) for lib in libs)
    env.update(MODE20='new',MODEL20=key)
if modules:env['LD_PRELOAD']=':'.join(modules)
p=sp.Popen(args,stdout=sys.stderr,env=env)
def stop(*unused):
    if p.poll() is None:
        p.terminate()
        try:p.wait(7)
        except sp.TimeoutExpired:p.kill();p.wait()
    if unused:sys.exit(1)
signal.signal(signal.SIGTERM,stop)
def post(path,body=None):
    req=web.Request(root+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with web.build_opener(web.ProxyHandler({})).open(req,timeout=240) as r:return json.load(r)
def tok(s):return post('/tokenize',dict(content=s,add_special=False,parse_special=True))['tokens']
def cool(limit=67):
    t0=time.monotonic()
    while read('Temperature',0)>limit:
        if time.monotonic()-t0>140:raise RuntimeError('cooling')
        time.sleep(.4)
def infer(ids,n):
    cool()
    t0=time.monotonic()
    z=post('/completion',dict(prompt=ids,n_predict=n,cache_prompt=True,temperature=0,seed=61,return_tokens=True,stream=False))
    t=z['timings']
    assert z['tokens_evaluated']==t['prompt_n']+t['cache_n']==len(ids),(len(ids),t)
    elapsed=time.monotonic()-t0
    with open(tag+'.requests','a') as f:
        print(json.dumps(dict(digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),depth=len(ids),limit=n,
            generated=t['predicted_n'],tokens=z['tokens'],text=z['content'])),file=f)
    return z,elapsed
def bench():
    for _ in range(1200):
        if p.poll()!=None:raise RuntimeError('server exit '+str(p.returncode))
        try:
            if post('/health').get('status')=='ok':break
        except (OSError,ValueError):pass
        time.sleep(.25)
    else:raise RuntimeError('health')
    questions=json.loads((src/'questions.json').read_text())
    source='\n'.join(line[9:] for line in Path('corpus/prefix.conllu').read_text().splitlines() if line.startswith('# text = '))
    if '-wide' in tag:
        from wide33 import exercise as wide
        return wide(tag,source,post,infer,cool,root)
    marker='<<<CORPUS_SLOT>>>'
    def prompt(q):
        return post('/apply-template',dict(messages=[dict(role='user',content=q)]))['prompt']
    template=prompt('Achtergrondtekst uit een verzameling encyclopedische zinnen.\n'+marker+'\nEinde achtergrondtekst. Beantwoord de volgende afzonderlijke vraag en negeer de bovenstaande tekst.\n<<<QUESTION_SLOT>>>')
    a,b=template.split(marker)
    prefix=tok(a+source)
    assert len(prefix)>16384
    facts=json.loads((src/'facts.json').read_text())
    for pos,name,num,city in facts:
        code=tok(f'\nArchiefbericht. Project {name} heeft dossiernummer {num}. De vestigingsplaats van project {name} is {city}.\n')
        prefix[pos:pos+len(code)]=code
    infer(tok(prompt(questions['nl'])),16)
    if tag.endswith('-branches'):
        from branches41 import exercise as branches
        return branches(prefix,infer)
    if tag.endswith('-fine'):
        from fine31 import exercise as fine,offsets,transfer_offsets
        from profile34 import OTHER
        return fine(prefix,infer,transfer_offsets if key in OTHER else offsets)
    if tag.endswith('-boundary'):
        from boundaries26 import exercise as probe
        return probe(prefix,infer)
    from chat import exercise
    # Profile 22 caches BPE pieces. Size unseen question text outside
    # the measured process so preparing the benchmark cannot prime it.
    if not audit:
        import struct
        with sp.Popen(['./tokenize22',model],stdin=sp.PIPE,stdout=sp.PIPE,stderr=sp.DEVNULL) as helper:
            def independent(text):
                data=text.encode()
                helper.stdin.write(struct.pack('<I',len(data))+data)
                helper.stdin.flush()
                n=struct.unpack('<I',helper.stdout.read(4))[0]
                return list(struct.unpack('<%di'%n,helper.stdout.read(4*n)))
            try:
                exercise(tag,post,tok,prompt,prefix,template,questions,infer,cool,independent,root)
            finally:helper.stdin.close()
            assert helper.wait(timeout=10)==0
    else:
        exercise(tag,post,tok,prompt,prefix,template,questions,infer,cool,tok,root)
try:bench()
finally:stop()
