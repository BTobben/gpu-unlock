"""Model-specific chat templates, same writing prompts and exact token depths."""
from measure import *
import urllib.request as web,socket,hashlib
tag=sys.argv[1]
key=tag.split('-')[0]
meta=json.loads((src/'modern.json').read_text())[key]
model=Path('weights')/meta['name']
assert model.stat().st_size==meta['size']
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
root='http://127.0.0.1:'+str(port)
chat='-chat' in tag
layers=99
args=[B/'llama-server','--offline','-m',model,'--host','127.0.0.1','--port',str(port),'--alias',key,
      '--no-ui','--cors-origins','localhost','--no-context-shift','-np','1','-c','17408' if chat else '16640','-ngl',str(layers),
      '-b','128','-ub','128','-t','8','-fa','on','-ctk','f16','-ctv','f16','--cache-ram','0',
      '--ctx-checkpoints','3','--fit','off','--temp','0','--seed','61','--no-warmup','--reasoning','off','--log-verbosity','4']
profile=tag.split('-')[1]
audit=not tag.endswith('-clean')
env=dict(os.environ)
modules=[]
if audit:
    modules.append(str(Path('audit.so').resolve()))
    env['TRACE20']=str(Path(tag+'.f32').resolve())
assert profile in ('stock','new','plus') and (key=='q4' or profile!='plus')
if profile!='stock':
    if key=='q4':
        if profile=='new':modules.append(str(Path('extra4.so').resolve()))
        modules.append(str(Path('pascal20.so').resolve()))
    else:modules.append(str(Path('pascal9.so').resolve()))
    env['MODE20']=profile
    env['MODEL20']=key
    modules.extend(str(Path(lib).resolve()) for lib in ('pick20.so','graphs.so'))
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
    if chat:
        from chat import exercise
        return exercise(tag,post,tok,prompt,prefix,template,questions,infer,cool)
    old=0
    for d in (8192,16384):
        # Keep a reusable prefix even for models with recurrent state.
        prefill=[]
        for end in range(old+1024,d+1,1024):
            z,wall=infer(prefix[:end],1)
            prefill.append(z['timings'])
            print('P19 fill',tag,end,z['timings']['prompt_n'],file=sys.stderr,flush=True)
        old=d
        for name in ['nl','verhaal','brief','water','night']:
            tail=tok(b.replace('<<<QUESTION_SLOT>>>',questions[name]))
            ids=prefix[:d-len(tail)]+tail
            assert len(ids)==d
            z,wall=infer(ids,128)
            t=z['timings']
            n=t['predicted_n']
            assert n==len(z['tokens']) and n>1 and t['predicted_ms']>0
            print(json.dumps(dict(model=key,tag=tag,ngl=layers,depth=d,name=name,ids=z['tokens'],text=z['content'],wall=wall,
                prompt_digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),template=template if name=='nl' else None,
                rate=(n-1)*1000/t['predicted_ms'],timings=t,prefill=prefill if name=='nl' else [])),flush=True)
            print('P19 task',tag,d,name,n,t['prompt_n'],round((n-1)*1000/t['predicted_ms'],3),file=sys.stderr,flush=True)
        selected=[0,1,2] if d==8192 else [0,2,4]
        queries=[]
        for zone,idx in zip(['begin','midden','eind'],selected):
            pos,name,num,city=facts[idx]
            queries.extend([(zone,'nummer',pos,f'Wat is het dossiernummer van project {name}? Geef uitsluitend de zes cijfers.',num),
                (zone,'plaats',pos,f'In welke stad is project {name} gevestigd? Geef alleen de plaatsnaam.',city)])
        queries.append(('controle','ontbreekt',-1,'Wat is het dossiernummer van project Leisteen? Antwoord met alleen het nummer of ONBEKEND als het niet vermeld is.','ONBEKEND'))
        if d==16384:
            # Additional held-back project and combined retrieval, not part of the 14 core scores.
            queries.extend([('extra','plaats',11620,'Waar is het project IJsvogel gevestigd? Geef alleen de stad.','Haarlem'),
                ('extra','nummer',11620,'Welk dossier hoort bij IJsvogel? Antwoord met alleen de zes cijfers.','654239'),
                ('extra','combinatie',-1,'Noem achtereenvolgens de dossiernummers van Duinroos en IJsvogel. Geef alleen de twee nummers gescheiden door een spatie.','819546 654239')])
        for zone,field,pos,query,truth in queries:
            tail=tok(b.split('Beantwoord de volgende')[0]+'Beantwoord de vraag aan de hand van de archiefberichten. '+query+b.split('<<<QUESTION_SLOT>>>')[1])
            ids=prefix[:d-len(tail)]+tail
            z,wall=infer(ids,20 if field=='combinatie' else 12)
            actual=z['content']
            ok=actual.strip(' .!\n').casefold()==truth.casefold()
            extra=None
            if not ok and z['timings']['predicted_n']>=(20 if field=='combinatie' else 12):
                full,_=infer(ids,96)
                extra=dict(text=full['content'],ids=full['tokens'],length=full['timings']['predicted_n'],
                           same_prefix=full['tokens'][:len(z['tokens'])]==z['tokens'])
            print(json.dumps(dict(model=key,tag=tag,ngl=layers,depth=d,extended=extra,name='qa',query=query,position=pos,expected=truth,
                text=actual,ok=ok,ids=z['tokens'],prompt_digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                wall=wall,timings=z['timings'])),flush=True)
            print('P19 answer',tag,d,field,ok,file=sys.stderr,flush=True)
try:bench()
finally:stop()
