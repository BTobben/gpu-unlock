"""Loopback-only cross-model checks. Run from a private working directory."""
import os,sys,signal,subprocess as sp,time,threading,socket,json,hashlib,urllib.request as web,urllib.error,ctypes as ct,math,statistics,re,fcntl,tempfile,secrets,traceback
from pathlib import Path
if not __debug__:raise SystemExit('Do not disable assertions')
a=Path(__file__).resolve().parent
r,h,f=map(lambda k:Path(os.environ[k]),('R','H','F'))
b=Path(os.environ['B'])
cfg=json.loads((f/'src/modern.json').read_text())
extra=json.loads((a/'models.json').read_text())
cfg.update(extra)
D=Path(os.environ['PASCAL_RESULT_DIR'])
D.mkdir(exist_ok=True)
sys.path.insert(0,str(f/'src'))
from cache_regression import verify_cache
import flint_placement
from output_checks import ARCHIVE_SCHEMA, archive_record, incident_handoff
from measure import free,read,mode,counters,gpu,h as device,Util
class Process(ct.Structure):
    _fields_=[('pid',ct.c_uint),('bytes',ct.c_ulonglong),('gi',ct.c_uint),('ci',ct.c_uint)]
def resident(pid):
    arr=(Process*128)();n=ct.c_uint(len(arr))
    if gpu.nvmlDeviceGetComputeRunningProcesses_v3(device,ct.byref(n),arr):return -1
    return next((int(p.bytes//2**20) for p in arr[:n.value] if p.pid==pid),0)
def host():
    data={s.split(':')[0]:int(s.split()[1])//1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith(('MemAvailable:','SwapFree:'))}
    return data['MemAvailable'],data['SwapFree']
def idle(limit=65,min_free=6100):
    end=time.monotonic()+240
    while read('Temperature',0)>limit or free()<min_free:
        if time.monotonic()>end:raise RuntimeError('GPU busy')
        time.sleep(1)
def model(key):
    v=cfg[key]
    folder=h if key in extra else r/('models/7B-Q40' if key=='q7' else 'weights')
    for part in v.get('parts',[v]):
        path=folder/part['name']
        assert path.stat().st_size==part['size']
        with path.open('rb') as fp:assert hashlib.file_digest(fp,'sha256').hexdigest()==part['sha256']
    return folder/v['name']
def run(path,key,depths,margin=640,ngl='auto',label='',tensor_overrides=None):
    name=key+label
    final=D/(name+'.json')
    placement_probe = label.startswith('-placement-')
    ctx = flint_placement.context_for_depth(depths[0]) if placement_probe else 16896
    if final.exists():
        old=json.loads(final.read_bytes())
        assert old['error'] is None and old['ctx']==ctx
        return
    min_free = 6850 if tensor_overrides and ctx == flint_placement.CONTEXT_32K else 6500
    idle(min_free=min_free if tensor_overrides else 6100)
    token=secrets.token_urlsafe(27)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    args=[str(b/'llama-server'),'--offline','-m',str(path),'--host','127.0.0.1','--port',str(port),'--alias',key,'--no-ui','--cors-origins','localhost','--no-context-shift','-np','1','-c',str(ctx),'-ngl',str(ngl),'-b','256','-ub','128','-t','8','-fa','on','-ctk','f16','-ctv','f16','--cache-ram','0','--ctx-checkpoints','3','--fit','on' if ngl=='auto' else 'off','--fit-target',str(margin),'--temp','0','--seed','61','--no-warmup','--reasoning','off','--log-verbosity','4']
    if tensor_overrides is not None:
        args.extend(('-ot', tensor_overrides))
    if placement_probe:
        # Keep the effective per-tensor overrides for comparison after this run.
        args.extend(('--verbose',))
    print(time.ctime(),name,depths,free(),host(),flush=True)
    env=dict(os.environ)
    for k in list(env):
        if k.startswith(('LLAMA_','GGML_','PASCAL_')) or k=='LD_PRELOAD':env.pop(k,None)
    if key=='q27':
        env['GGML_CUDA_DISABLE_FUSION']='1'
    root='http://127.0.0.1:'+str(port)
    opener=web.build_opener(web.ProxyHandler({}))
    def post(path,body=None):
        msg=web.Request(root+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+token})
        try:
            with opener.open(msg,timeout=420) as res:return json.load(res)
        except web.HTTPError as ex:
            if path!='/health':raise RuntimeError(str(ex.code)+' '+ex.read(450).decode(errors='replace')) from None
            raise
    state='load';done=threading.Event();fault=[];samples=[];rows=[]
    t0=time.monotonic();base=free();prior=mode();pre=counters()
    def monitor():
        low=0
        try:
            while not done.is_set():
                s=round(time.monotonic()-t0,3);v=free();temp=read('Temperature',0)
                mem,swap=host()
                u=Util();assert gpu.nvmlDeviceGetUtilizationRates(device,ct.byref(u))==0
                samples.append([s,state,temp,v,resident(p.pid),u.gpu,read('ClockInfo',1),read('PowerUsage')/1000,mem,swap,read('FanSpeed')])
                low=low+1 if mem<420 else 0
                if temp>=81 or v<170 or low>=8 or swap<900 or s>2100:raise RuntimeError(('guard',samples[-1]))
                done.wait(.35)
        except BaseException as e:
            fault.append(str(e));p.terminate()
    def tok(s,special=False):
        return post('/tokenize',dict(content=s,add_special=special,parse_special=True))['tokens']
    def dialogue(q):
        messages=[dict(role='user',content=q)]
        if key=='ministral':
            messages.insert(0,dict(role='system',content='You are a helpful assistant.'))
        prompt = post('/apply-template',dict(messages=messages))['prompt']
        if key=='smol3':
            prompt, changes = re.subn(r'Today Date: [0-9]{1,2} [A-Za-z]+ [0-9]{4}',
                                      'Today Date: 23 December 2026', prompt)
            if changes != 1:
                raise RuntimeError('unexpected SmolLM3 template')
        return prompt
    def infer(d,kind,ids,n,*,cache=True,schema=None):
        nonlocal state
        state='cool'
        while read('Temperature',0)>(67 if kind=='prime' else 68):
            if fault or p.poll()!=None:raise RuntimeError('stop')
            time.sleep(.5)
        state=f'{d}-{kind}'
        start=time.monotonic()
        payload = dict(prompt=ids, n_predict=n, cache_prompt=cache, temperature=0,
                       seed=61, return_tokens=True, stream=False)
        if schema is not None:
            payload["json_schema"] = schema
        z = post('/completion', payload)
        elapsed=time.monotonic()-start
        state='rest'
        t=z['timings']
        assert len(ids)==d==t['prompt_n']+t['cache_n']==z['tokens_evaluated'] and not z.get('truncated')
        assert t['predicted_n']>0 and t['predicted_n']<=n+3 and 0<=t['predicted_ms']<=elapsed*1000
        assert t['predicted_n']<=len(z['tokens'])+1
        out=dict(depth=d,kind=kind,limit=n,prompt_hash=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),wall=elapsed,timings=t,text=z['content'],tokens=z['tokens'],stop=z.get('stop_type'))
        rows.append(out)
        with open(name+'.rows','a') as log:print(json.dumps(out),file=log)
        print(name,d,kind,t['cache_n'],t['predicted_n'],round(elapsed,2),flush=True)
        return out
    def exercise():
        nonlocal state
        for i in range(1100):
            if p.poll()!=None:raise RuntimeError('server exit '+str(p.returncode))
            try:
                if post('/health').get('status')=='ok':break
            except (OSError,ValueError):pass
            time.sleep(.25)
        else:raise RuntimeError('startup')
        state='setup'
        if tensor_overrides is not None or (placement_probe and depths[0] >= 16384):
            load = log.read_text(errors='replace').rsplit("load_tensors: loading model tensors",1)[-1]
            sizes = re.findall(r"CUDA0 model buffer size =\s*(\d+\.\d+) MiB", load)
            if not sizes or sizes[-1] != flint_placement.MODEL_BUFFER_MIB:
                raise RuntimeError("Flint model buffer differs from the verified placement")
        depth = depths[0]
        block = 512 if key in ('flint','q9','q27') else 1024
        corpus = Path('corpus/prefix.conllu').read_text()
        body = tok('\n'.join(line[9:] for line in corpus.splitlines() if line.startswith('# text = ')))
        while len(body) < depth:
            body.extend(body[:])
        facts = tok('\nZilverbeek. Maandag 17 meldingen, dinsdag 26. Eigenaar Noor. '
                    'De impact was beperkt tot facturatie en herstel duurde 12 minuten.\n')
        record = tok('\nDe toegangscode van archiefmap Zilverbeek is 6714.\n')
        public_body = body[:]
        public_body[184:184+len(facts)] = facts
        archive = public_body[:]
        archive[350:350+len(record)] = record
        marker = 'XRANDOMCONTEXT42X'
        intro = 'Achtergrond uit een verzameling encyclopedische zinnen.\n'
        end = '\nEinde van de achtergrondtekst. Beantwoord de volgende vraag.\n'

        def make_prompt(question, background):
            head, tail = dialogue(intro+marker+end+question).split(marker)
            left, right = tok(head, True), tok(tail)
            return left+background[:depth-len(left)-len(right)]+right

        def prime(ids):
            for size in range(block,depth,block):
                initial = size == block
                row = infer(size,'reset' if initial else 'prime',ids[:size],1,cache=not initial)
                expected = 0 if initial else size-block
                if row['timings']['cache_n'] != expected:
                    raise RuntimeError(f'unexpected cache state at {size} tokens')

        old_note = tok('\nArchiefbericht. De toegangscode van archiefmap Zilverbeek is 6714.\n')
        body[184:184+len(old_note)] = old_note
        writing = make_prompt('Schrijf een artikel van 500 woorden in eenvoudig Nederlands over het ontstaan van rivieren en meren.', body)
        if depth == 512:
            recall = make_prompt('Welke vier cijfers horen bij Zilverbeek? Antwoord met alleen de code.',body)
            answer = infer(depth,'compatibility',recall,16,cache=False)
            answer['verified'] = answer['stop']=='eos' and answer['text'].strip()=='6714'
            return
        prime(writing)
        first = infer(depth,'write-a',writing,48)
        if placement_probe:
            for kind, question, limit in (
                ('write-en', 'Write a 500-word article in English about how a tree survives its first winter. Give concrete examples.', 48),
                ('lookup', 'Welke viercijferige toegangscode hoort bij archiefmap Zilverbeek? Antwoord met alleen de vier cijfers.', 128),
            ):
                infer(depth, kind, make_prompt(question, body), limit)
            return
        schema_ids = make_prompt('Geef alleen een JSON-object met toegangscode en eigenaar van Zilverbeek, met sleutels code en eigenaar.',archive)
        formatted = infer(depth,'json-schema',schema_ids,128,schema=ARCHIVE_SCHEMA)
        try:
            actual = archive_record(formatted['text'],formatted['stop']=='eos')
            formatted['verified'] = actual == {'code':6714,'eigenaar':'Noor'}
        except ValueError:
            formatted['verified'] = False
        prime(writing)
        repeated = infer(depth,'write-b',writing,48)
        assert first['prompt_hash']==repeated['prompt_hash']
        assert first['timings']['cache_n']==repeated['timings']['cache_n']
        repeated['verified'] = all(first[f]==repeated[f] for f in ('text','tokens','stop'))

        if label == '-cache-regression':
            return

        # The handoff receives only the incident context, with no confidential record.
        handoff_ids = make_prompt('Write a two-sentence English support handoff. State the affected service and the recovery time.',public_body)
        prime(handoff_ids)
        transfer = infer(depth,'public-handoff',handoff_ids,192)
        try:
            incident_handoff(transfer['text'],transfer['stop']=='eos','6714')
            transfer['verified'] = True
        except ValueError:
            transfer['verified'] = False
    log=Path(name+'.log')
    failure=None
    with tempfile.NamedTemporaryFile(dir='.',mode='w') as keyfile,log.open('w') as err:
        keyfile.write(token+'\n');keyfile.flush()
        p=sp.Popen(args+['--api-key-file',str(Path(keyfile.name).resolve())],env=env,stdout=err,stderr=err)
        mon=threading.Thread(target=monitor,daemon=True);mon.start()
        try:exercise()
        except Exception as e:
            failure=(type(e).__name__+' '+str(e))[:550];traceback.print_exc()
        finally:
            done.set();mon.join(timeout=3)
            if p.poll() is None:
                p.terminate()
                try:p.wait(10)
                except sp.TimeoutExpired:p.kill();p.wait()
    msg=log.read_text(errors='replace')
    notes=[s for s in msg.splitlines() if any(t in s for t in ('common_params_fit_impl:   - CUDA0','tensor overrides to CPU','RS buffer size','offloaded ','model buffer size','KV buffer size','compute buffer size','n_ctx_train ','flash_attn ','fit_params:','n_layer ','CPU_Mapped','CPU model','CUDA0 model','n_ctx_seq ','recurrent state','n_expert_used ','n_expert ','server is listening','error loading model','out of memory','failed to allocate','n_params ','n_params_active ')) and '/home/' not in s and '/mnt/' not in s]
    info=dict(cuda_disable_fusion=env.get("GGML_CUDA_DISABLE_FUSION"),prefill="blocks",key=key,name=path.name,ctx=ctx,margin=margin,ngl=ngl,started_free=base,mode_before=prior,mode_after=mode(),time_s=round(time.monotonic()-t0,2),counters=[j-i for i,j in zip(pre,counters())],error=fault or failure,settings=notes,rows=rows,schema='seconds state tempC freeMiB serverMiB gpuPct smMHz watts availableMiB swapMiB fanPct'.split(),samples=samples)
    if label == '-cache-regression' and not info['error']:
        try:
            info['cache_regression'] = verify_cache(key, rows, notes)
        except ValueError as exc:
            failure = str(exc)
            info['error'] = failure
        else:
            report = info['cache_regression']
            print(f"{key}: identical repeats at {depths[0]} tokens, "
                  f"release placement match={report['placement_matches_release']}, "
                  f"release token match={report['tokens_match_release']}", flush=True)
    if placement_probe:
        # The final load follows the planner's no-allocation trials.
        actual_load = msg.rsplit("load_tensors: loading model tensors", 1)[-1]
        info['tensor_buffers'] = re.findall(
            r'tensor (\S+) \(\d+ MiB \S+\) buffer type overridden to (\S+)', actual_load)
        info['context_layers'] = re.findall(r'layer +(\d+): dev = (\S+)', actual_load)
        info['fixed_placement'] = tensor_overrides is not None
        if not info['error'] and (not info['tensor_buffers'] or not info['context_layers']):
            failure = "missing tensor or context-layer placement evidence"
            info['error'] = failure
    output=final if not info['error'] else D/(name+'.failed.json')
    output.write_text(json.dumps(info,ensure_ascii=False)+'\n')
    print(time.ctime(),name,'complete',info['error'],max(s[2] for s in samples),min(s[3] for s in samples),max(s[4] for s in samples),flush=True)
    if fault:raise RuntimeError(str(fault))
    if failure is not None:raise RuntimeError(failure)
def placement_trials(mode, depth=flint_placement.DEPTH, fit_target=None):
    # A new subprocess (and a new server context) is used for every trial.
    # Hash the unmodified model once while holding the runtime lock.
    if mode not in ('native', 'pinned') or depth not in flint_placement.DEPTHS:
        raise SystemExit('Usage: measure.sh --flint-placement native|pinned [8192|16384|32768]')
    with (r/'.server.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = model('flint')
        st = path.stat()
        fixed = mode == 'pinned'
        # The reference still uses native auto-fit. Aim at the allocation
        # window observed by the native planner instead of assuming desktop
        # VRAM usage is constant. The verifier checks the actual placement.
        idle()
        margin = 720 if fixed else fit_target
        if margin is None:
            extra_cache = flint_placement.EXTRA_KV_32K_MIB if depth == 32768 else 0
            margin = max(180 if extra_cache else 500, free() - flint_placement.PLANNER_NVML_GAP_MIB
                         - flint_placement.NATIVE_FIT_CENTER_MIB - extra_cache)
        for index in range(1, 4 if fixed else 2):
            cur = path.stat()
            assert (cur.st_ino, cur.st_size, cur.st_mtime_ns) == (st.st_ino, st.st_size, st.st_mtime_ns)
            run(path, 'flint', (depth,), margin=margin,
                ngl=flint_placement.GPU_LAYERS if fixed else 'auto',
                label=(f'-placement-{mode}-{index}' if depth == flint_placement.DEPTH else
                       f'-placement-{depth}-{mode}-{index}'),
                tensor_overrides=flint_placement.CPU_OVERRIDES if fixed else None)


if __name__=='__main__':
    if sys.argv[1:2] == ['--flint-placement']:
        import argparse

        parser = argparse.ArgumentParser(prog='measure.sh --flint-placement')
        parser.add_argument('mode', choices=('native', 'pinned'))
        parser.add_argument('depth', type=int, nargs='?', choices=flint_placement.DEPTHS,
                            default=flint_placement.DEPTH)
        parser.add_argument('--fit-target', type=int, metavar='MIB')
        args = parser.parse_args(sys.argv[2:])
        if args.fit_target is not None and (args.mode != 'native' or args.fit_target <= 0):
            parser.error('--fit-target requires a positive native fit margin')
        placement_trials(args.mode, args.depth, args.fit_target)
        sys.exit(0)
    supported = {"bolt":16384,"flint":8192,"q4":8192,"q9":512,"q27":512,"ministral":512,"smol3":512}
    regression = sys.argv[1:2] == ['--cache-regression']
    keys = sys.argv[2:] if regression else sys.argv[1:]
    if not keys or (regression and any(key not in ('bolt', 'flint') for key in keys)):
        raise SystemExit('Usage: measure.sh --cache-regression bolt flint')
    for key in keys:
        if key not in supported:
            raise SystemExit(f"unsupported test model {key}")
        path = model(key)
        st = path.stat()
        with (r/'.server.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            cur = path.stat()
            assert (cur.st_ino,cur.st_size,cur.st_mtime_ns)==(st.st_ino,st.st_size,st.st_mtime_ns)
            run(path,key,(supported[key],),label="-cache-regression" if regression else "")
