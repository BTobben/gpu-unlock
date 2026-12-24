"""Loopback smoke tests of the shipped launcher and the stock response."""
from measure import *
import socket,urllib.request as web,urllib.error,secrets,tempfile
key,profile=sys.argv[1].split('-')
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
root='http://127.0.0.1:'+str(port)
token=secrets.token_urlsafe(24)
def req(path,body=None,auth=True):
    headers={'Content-Type':'application/json'}
    if auth:headers['Authorization']='Bearer '+(token if auth is True else auth)
    q=web.Request(root+path,data=None if body is None else json.dumps(body).encode(),headers=headers)
    return web.build_opener(web.ProxyHandler({})).open(q,timeout=140)
def query(path,body=None):
    with req(path,body) as r:return json.load(r)
def test():
    for _ in range(1200):
        if server.poll() is not None:raise RuntimeError('launcher exit')
        try:
            if query('/health').get('status')=='ok':break
        except (OSError,ValueError):pass
        time.sleep(.25)
    else:raise RuntimeError('health')
    assert key in [x['id'] for x in query('/v1/models')['data']]
    path='/v1/chat/completions'
    data=dict(model=key,temperature=0,max_tokens=48,seed=61,messages=[dict(role='user',content='Leg in gewone Nederlandse woorden uit waarom ijs op water drijft.')])
    for credentials in (False, 'invalid-test-key'):
        try:req(path,data,credentials)
        except web.HTTPError as e:assert e.code==401
        else:raise RuntimeError('missing authentication')
    def chat(stream,cache):
        body=dict(data,cache_prompt=cache,stream=stream)
        if not stream:
            reply=query(path,body)
            text=reply['choices'][0]['message']['content']
            timings=reply['timings']
        else:
            body['stream_options']={'include_usage':True}
            parts=[];done=False;timings=None
            with req(path,body) as response:
                assert 'text/event-stream' in response.headers['Content-Type']
                for line in response:
                    if not line.startswith(b'data:'):continue
                    chunk=line[5:].strip()
                    if chunk==b'[DONE]':done=True;break
                    reply=json.loads(chunk)
                    if reply.get('timings'):timings=reply['timings']
                    for choice in reply['choices']:parts.append(choice['delta'].get('content') or '')
            assert done
            text=''.join(parts)
        assert text and timings
        return dict(text=text,cached=timings['cache_n'],fresh=timings['prompt_n'],tokens=timings['predicted_n'])
    first=chat(False,True)
    repeated=chat(True,True)
    # A cached last token can take a different CUDA path from a complete
    # prefill. Match both cache conditions across transports independently.
    warm=chat(False,True)
    cold=chat(True,False)
    print('CHAT37',json.dumps([first,repeated,warm,cold]),file=sys.stderr,flush=True)
    assert first['cached']==cold['cached']==0
    assert first==cold and repeated==warm
    answer=first['text']
    other=query('/v1/completions',dict(model=key,prompt='The reason the sky looks blue is',max_tokens=16,temperature=0))['choices'][0]['text']
    assert other
    # Fixed seeds, context changes and settings that must take the
    # generic sampler path. These checks do not contribute timing data.
    checks=[]
    background=('Een gewone zin over een dorp aan de rivier. '*48)
    for code,options in [('4127',{}),('8235',{}),('1796',dict(frequency_penalty=0.25)),
                         ('5048',dict(temperature=.6,seed=95)),('8301',dict(response_format={'type':'json_object'}))]:
        request=background+'\nDe huidige code is '+code+'. '
        request+=('Geef de code in JSON met de sleutel "code".' if 'response_format' in options else 'Geef alleen de vier cijfers van de huidige code terug.')
        payload=dict(data,messages=[dict(role='user',content=request)],max_tokens=32)
        resp=query(path,dict(payload,**options))
        value=resp['choices'][0]['message']['content']
        assert value
        checks.append(dict(code=code,text=value,usage=resp['usage']['completion_tokens'],stop=resp['choices'][0]['finish_reason']))
    print(json.dumps(dict(model=key,chat=answer,cold=first,warm=warm,stream_equal=True,completion=other,unauthenticated=401,checks=checks)),flush=True)
def stop(*args):
    if server.poll() is None:
        server.terminate()
        try:server.wait(8)
        except sp.TimeoutExpired:server.kill();server.wait()
    if args:sys.exit(1)
with tempfile.NamedTemporaryFile(dir='.',mode='w') as f:
    f.write(token+'\n');f.flush()
    env=dict(os.environ,PASCAL_DIR=os.environ['R'],PASCAL_MODEL_DIR=os.getcwd(),PASCAL_PORT=str(port),PASCAL_KEY_FILE=str(Path(f.name).resolve()))
    args=['bash',(o.parent if o.name=='smoke' else o)/'serve.sh',key]+([] if profile=='stock' else [profile])
    server=sp.Popen(args,env=env,stdout=sys.stderr)
    signal.signal(signal.SIGTERM,stop)
    try:test()
    finally:stop()
