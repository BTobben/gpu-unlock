from measure import *
import urllib.request as web,urllib.error,hashlib,socket
tag=sys.argv[1].removesuffix('-test')
stock=tag.startswith('stock')
kv='f16'
server=str(B/'llama-server') if stock else ('./server18' if tag=='pick' else './server19')
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
alias='pascal-qwen'
root='http://127.0.0.1:'+str(port)
ram=0
args=[server,'--offline','-m',gguf[0],'--host','127.0.0.1','--port',str(port),'--alias',alias,'--no-ui','--cors-origins','localhost','--no-context-shift','-np','1','-c','16640','-ngl','99','-b','128','-ub','128','-t','8','-fa','on','-ctk',kv,'-ctv',kv,'--cache-ram',str(ram),'--ctx-checkpoints','0','--fit','off','--temp','0','--seed','61','--no-warmup']
if not stock:args+=['--spec-type','ngram-simple','--spec-ngram-simple-size-m','3']
logenv=dict(os.environ,LD_PRELOAD=str(Path('audit.so').resolve()),TRACE14=str(Path(sys.argv[1]+'.f32').resolve()))
if tag!='replay':logenv.pop('PASCAL_REPLAY19',None)
p=sp.Popen(args,stdout=sys.stderr,env=logenv)
def stop(*unused):
    if p.poll() is None:
        p.terminate()
        try:p.wait(7)
        except sp.TimeoutExpired:p.kill();p.wait()
    if unused:sys.exit(1)
signal.signal(signal.SIGTERM,stop)
def req(path,body=None,timeout=160):
    r=web.Request(root+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    return web.build_opener(web.ProxyHandler({})).open(r,timeout=timeout)
def post(path,body=None):
    with req(path,body) as r:return json.load(r)
def cool(t=66):
    start=time.monotonic()
    while read('Temperature',0)>t:
        if time.monotonic()-start>160:raise RuntimeError('cooling')
        time.sleep(.5)
def tok(s):return post('/tokenize',dict(content=s,add_special=False,parse_special=True))['tokens']
questions=json.loads((src/'questions.json').read_text())
def record(d):
    print(json.dumps(d,ensure_ascii=True),flush=True)
    print('HTTP10',tag,d['name'],d.get('depth'),d.get('rate'),d.get('timings',{}).get('draft_n'),d.get('usage',{}).get('prompt_tokens'),file=sys.stderr,flush=True)
def ready():
    for _ in range(1200):
        if p.poll()!=None:raise RuntimeError('server exit '+str(p.returncode))
        try:
            if post('/health').get('status')=='ok':break
        except (OSError,ValueError):pass
        time.sleep(.25)
    else:raise RuntimeError('health')
    assert alias in [x['id'] for x in post('/v1/models')['data']]
def chat(key,n=128):
    cool()
    payload=dict(model=alias,messages=[dict(role='user',content=questions[key])],temperature=0,seed=61,max_tokens=n,stream=False)
    t0=time.monotonic();z=post('/v1/chat/completions',payload);wall=time.monotonic()-t0
    d=z['timings'];usage=z['usage'];choice=z['choices'][0]
    assert usage['completion_tokens']==d['predicted_n'] and usage['completion_tokens']>1
    record(dict(name=key,depth=0,usage=usage,timings=d,wall=wall,rate=(usage['completion_tokens']-1)*1000/d['predicted_ms'],text=choice['message']['content'],finish=choice['finish_reason']))
def long():
    corpus='\n'.join(line[9:] for line in Path('corpus/prefix.conllu').read_text().splitlines() if line.startswith('# text = '))
    prefix=tok('<|im_start|>system\nJe bent een behulpzame assistent. Gebruik de achtergrondtekst als bron voor vragen over projecten.<|im_end|>\n<|im_start|>user\nAchtergrondtekst uit een verzameling encyclopedische zinnen.\n'+corpus)
    assert len(prefix)>16384
    facts=json.loads((src/'facts.json').read_text())
    for pos,name,num,city in facts:
        code=tok(f'\nArchiefbericht. Project {name} heeft dossiernummer {num}. De vestigingsplaats van project {name} is {city}.\n')
        prefix[pos:pos+len(code)]=code
    def completion(ids,n):
        return post('/completion',dict(prompt=ids,n_predict=n,cache_prompt=True,temperature=0,seed=61,return_tokens=True,stream=False))
    old=0
    build_ms=0
    for depth in (8192,16384):
        for end in range(old+1024,depth+1,1024):
            cool(66);z=completion(prefix[:end],1)
            build_ms+=z['timings']['prompt_ms']
            assert z['tokens_evaluated']==end,(end,z['tokens_evaluated'])
            print('FILL10',tag,end,z['timings']['prompt_n'],file=sys.stderr,flush=True)
        old=depth
        for key in ['nl','verhaal','brief','water','night']:
            tail=tok('\nEinde achtergrondtekst. Beantwoord de volgende afzonderlijke vraag en negeer de bovenstaande tekst.\n'+questions[key]+'<|im_end|>\n<|im_start|>assistant\n')
            ids=prefix[:depth-len(tail)]+tail
            assert len(ids)==depth
            cool(66);t0=time.monotonic();z=completion(ids,128);wall=time.monotonic()-t0
            d=z['timings'];n=z['tokens_predicted']
            assert z['tokens_evaluated']==depth and n==d['predicted_n'] and 1<n<=128
            record(dict(name=key,depth=depth,kv=kv,prompt_digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),prompt_n=z['tokens_evaluated'],cached=z.get('tokens_cached'),timings=d,rate=(n-1)*1000/d['predicted_ms'],text=z['content'],ids=z.get('tokens',[]),wall=wall))
        # Identical shared source, independent questions, no generated answers in later requests.
        selected=[0,1,2] if depth==8192 else [0,2,4]
        queries=[]
        for zone,idx in zip(['begin','midden','eind'],selected):
            pos,name,num,city=facts[idx]
            queries.extend([(zone,'nummer',pos,f'Wat is het dossiernummer van project {name}? Geef uitsluitend de zes cijfers.',num),
                (zone,'plaats',pos,f'In welke stad is project {name} gevestigd? Geef alleen de plaatsnaam.',city)])
        queries.append(('controle','ontbreekt',-1,'Wat is het dossiernummer van project Leisteen? Antwoord met alleen het nummer of ONBEKEND als het niet vermeld is.','ONBEKEND'))
        if depth==16384:
            # Additional held-back project and combined retrieval, not part of the 14 core scores.
            queries.extend([('extra','plaats',11620,'Waar is het project IJsvogel gevestigd? Geef alleen de stad.','Haarlem'),
                ('extra','nummer',11620,'Welk dossier hoort bij IJsvogel? Antwoord met alleen de zes cijfers.','654239'),
                ('extra','combinatie',-1,'Noem achtereenvolgens de dossiernummers van Duinroos en IJsvogel. Geef alleen de twee nummers gescheiden door een spatie.','819546 654239')])
        for zone,field,pos,query,truth in queries:
            tail=tok('\nEinde achtergrondtekst. Beantwoord de vraag aan de hand van de archiefberichten. '+query+'<|im_end|>\n<|im_start|>assistant\n')
            ids=prefix[:depth-len(tail)]+tail
            cool(68);z=completion(ids,20 if field=='combinatie' else 12)
            assert z['tokens_evaluated']==depth
            actual=z['content'].strip()
            record(dict(name='extra' if zone=='extra' else 'qa',depth=depth,zone=zone,field=field,position=pos,query=query,expected=truth,
                text=actual,ok=actual.strip(' .!\n').casefold()==truth.casefold(),timings=z['timings'],
                prompt_digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest()))
def extra_checks():
    # Held back from the speed tests. Cross a 256-token KV boundary,
    # check prompt-cache changes, repeated phrases and non-Dutch text.
    for depth,key,cap in [(250,'de',96),(510,'fr',96),(1020,'copy',192)]:
        question=questions.get(key,'Kopieer dit patroon dertig keer letterlijk op afzonderlijke regels, zonder toelichting.\nRood, groen, blauw. Rood, groen, blauw.')
        tail=tok('\nBeantwoord alleen deze opdracht.\n'+question+'<|im_end|>\n<|im_start|>assistant\n')
        prefix=tok('<|im_start|>user\n'+'Achtergrond. De brug ligt aan een rivier. '*180)
        ids=prefix[:depth-len(tail)]+tail
        assert len(ids)==depth
        cool(67)
        z=post('/completion',dict(prompt=ids,n_predict=cap,cache_prompt=True,temperature=0,seed=61,return_tokens=True,stream=False))
        assert z['tokens_evaluated']==depth
        record(dict(name=key,depth=depth,query=question,prompt_digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            ids=z['tokens'],text=z['content'],timings=z['timings']))
try:
    ready()
    if sys.argv[1].endswith('-test'):extra_checks()
    else:
        chat('nl',16)
        long()
finally:stop()
