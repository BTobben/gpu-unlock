"""Model-native chat template, timed calls and separate exact score replay on a warm slot."""
from pathlib import Path
import json,sys,hashlib
from stream23 import stream
from wide25 import tasks
def exercise(tag,source,post,infer,cool,root):
    model=tag.split('-')[0]
    extended='-long-' in tag
    questions=[('long',192,'Schrijf een Nederlandstalig artikel van 500 woorden over hoe een rivier een landschap vormt. Geef concrete voorbeelden van erosie en sedimentatie.')] if extended else tasks
    def tok(s,special=False):
        return post('/tokenize',dict(content=s,add_special=special,parse_special=True))['tokens']
    def detok(ids):
        return post('/detokenize',dict(tokens=ids))['content']
    def render(content):
        messages=[dict(role='user',content=content)]
        text=post('/apply-template',dict(messages=messages))['prompt']
        return messages,tok(text,True)
    intro='Achtergrond uit een verzameling encyclopedische zinnen.\n'
    end='\nEinde achtergrondtekst. Beantwoord de volgende afzonderlijke vraag.\n'
    parts=source.splitlines()
    parts.insert(95,'Archiefbericht. De code van archiefmap Zilverbeek is 6714.')
    raw=tok('\n'.join(parts))
    assert len(raw)>17000
    _,base=render(intro+detok(raw[:17000])+end+'Leg de achtergrond uit.')
    assert len(base)>16384
    # Size all questions first, then prime the slot with the same IDs in both profiles.
    prompts={}
    for d in (8192,16384):
        for name,limit,question in questions:
            cut=d-64
            for _ in range(10):
                body=intro+detok(raw[:cut])+end+question
                messages,ids=render(body)
                if len(ids)==d:break
                cut+=d-len(ids)
            if len(ids)!=d:
                head=intro+detok(raw[:cut-12])
                for pad in range(24):
                    body=head+' x'*pad+end+question
                    messages,ids=render(body)
                    if len(ids)==d:break
            assert len(ids)==d and ids[:d-128]==base[:d-128] and 'Zilverbeek is 6714.' in body,(model,d,len(ids))
            digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest()
            prompts[d,name]=digest,dict(model=model,messages=messages,max_tokens=96 if name=='code' else limit,temperature=0,seed=61,cache_prompt=True)
    old=0
    with open(tag+'.flag','r+b',buffering=0) as switch:
        for d in (8192,16384):
            for stop in range(old+1024,d+1,1024):infer(base[:stop],1)
            old=d
            for stage,names in [('first',('kort','medium')),('second',('kort','medium')),('audit',('kort','medium','code'))]:
                if extended:names=("long",)
                switch.seek(0)
                switch.write(b'1' if stage=='audit' or ('-firstscore-' in tag and stage=='first') else b'0')
                for name in names:
                    digest,data=prompts[d,name]
                    cool()
                    z,elapsed,times=stream(root,data)
                    t=z['timings'];usage=z['usage'];choice=z['choices'][0]
                    text=choice['message']['content'];count=t['predicted_n']
                    assert usage['prompt_tokens']==t['prompt_n']+t['cache_n']==d,(model,d,t)
                    assert usage['completion_tokens']==count and 0<count<=data['max_tokens'] and text
                    print(json.dumps(dict(tag=tag,name=name,stage=stage,depth=d,limit=data['max_tokens'],prompt_digest=digest,
                        wall=elapsed,deltas=times,timings=t,text=text,stop=choice['finish_reason'],usage=usage)),flush=True)
            switch.seek(0);switch.write(b'0')
