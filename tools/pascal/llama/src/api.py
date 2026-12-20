"""Integration checks against the actual launcher, including authenticated SSE."""
from measure import *
import socket,secrets,tempfile,urllib.request as web,urllib.error
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
root='http://127.0.0.1:'+str(port)
key=secrets.token_urlsafe(24)
alias='pascal-qwen'
def req(path,body=None,auth=True):
    headers={'Content-Type':'application/json'}
    if auth:headers['Authorization']='Bearer '+key
    r=web.Request(root+path,data=None if body is None else json.dumps(body).encode(),headers=headers)
    return web.build_opener(web.ProxyHandler({})).open(r,timeout=160)
def post(path,body=None,auth=True):
    with req(path,body,auth) as r:return json.load(r)
def test():
    for _ in range(1200):
        if p.poll()!=None:raise RuntimeError('server exit '+str(p.returncode))
        try:
            if post('/health').get('status')=='ok':break
        except (OSError,ValueError):pass
        time.sleep(.25)
    else:raise RuntimeError('health')
    assert alias in [x['id'] for x in post('/v1/models')['data']]
    path='/v1/chat/completions'
    data=dict(model=alias,temperature=0,max_tokens=32,seed=61,messages=[dict(role='user',content='Wat is windenergie?'),dict(role='assistant',content='Energie uit bewegende lucht.'),dict(role='user',content='Hoe zet je die om in stroom? Geef een eenvoudige uitleg in het Nederlands.')])
    try: post(path,data,False)
    except web.HTTPError as e:assert e.code==401
    else:raise AssertionError('missing key accepted')
    z=post(path,data);ans=z['choices'][0]['message']['content']
    assert z['usage']['completion_tokens']==32 and ans
    assert bool(z['timings'].get('draft_n',0))==(os.getenv('PASCAL_MODE18') in ('duo','trio','base','pick','fast','pair'))
    pieces=[];done=False
    with req(path,dict(data,stream=True)) as stream:
        assert 'text/event-stream' in stream.headers['Content-Type']
        for line in stream:
            if not line.startswith(b'data:'):continue
            chunk=line[5:].strip()
            if chunk==b'[DONE]':done=True;break
            for item in json.loads(chunk)['choices']:pieces.append(item['delta'].get('content') or '')
    assert done and ''.join(pieces)==ans,(done,''.join(pieces),ans)
    c=post('/v1/completions',dict(model=alias,prompt='The reason the sky looks blue is',max_tokens=12,temperature=0))
    assert c['choices'][0]['text'] and c['usage']['completion_tokens']==12
    s=post(path,dict(data,temperature=.6,max_tokens=8))
    assert s['usage']['completion_tokens']==8 and not s['timings'].get('draft_n',0)
    print(json.dumps(dict(model=alias,health=True,models=True,missing_key=401,chat_tokens=32,draft=z["timings"].get("draft_n",0),chat=ans,stream_equal=True,done=done,completion_tokens=12,temperature_06_no_draft=True)))
def stop(*unused):
    if p.poll() is None:
        p.terminate()
        try:p.wait(7)
        except sp.TimeoutExpired:p.kill();p.wait()
    if unused:sys.exit(1)
with tempfile.NamedTemporaryFile(dir='.',mode='w') as f:
    f.write(key+'\n');f.flush()
    env=dict(os.environ,PASCAL_DIR=os.environ.get('R',os.getcwd()),PASCAL_PORT=str(port),PASCAL_KEY_FILE=str(Path(f.name).resolve()))
    p=sp.Popen(['bash',o/'serve.sh'],env=env,stdout=sys.stderr)
    signal.signal(signal.SIGTERM,stop)
    try:test()
    finally:stop()
