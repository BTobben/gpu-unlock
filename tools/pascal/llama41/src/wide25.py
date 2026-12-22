"""Small cross-model API workload, separate from the historical 4B comparison."""
import hashlib,json,sys
from stream23 import stream

tasks=[
    ('kort',32,'Leg in eenvoudig Nederlands uit waarom de lucht op een zonnige dag blauw is. Geef twee voorbeelden.'),
    ('medium',64,'Write a short paragraph describing how a young tree survives its first winter in the forest. Use a friendly tone.'),
    ('code',16,'Welke viercijferige code hoort bij archiefmap Zilverbeek? Antwoord met alleen de vier cijfers.'),
]
def exercise(tag,source,post,infer,cool,root):
    model=tag.split('-')[0]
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
    # Use a full native text prompt to prime the slot, then new questions.
    _,base=render(intro+detok(raw[:17000])+end+'Leg de achtergrond uit.')
    assert len(base)>16384
    old=0
    for d in (8192,16384):
        for stop in range(old+1024,d+1,1024):
            infer(base[:stop],1)
        old=d
        for name,limit,question in tasks:
            if name=='code' and '-long-' in tag:limit=96
            cut=d-64
            for _ in range(10):
                body=intro+detok(raw[:cut])+end+question
                messages,ids=render(body)
                if len(ids)==d:break
                cut+=d-len(ids)
            if len(ids)!=d:
                # A UTF-8 token boundary may jump across the desired depth.
                # Pad only the end of the unrelated background, never the question.
                head=intro+detok(raw[:cut-12])
                for pad in range(24):
                    body=head+' x'*pad+end+question
                    messages,ids=render(body)
                    if len(ids)==d:break
            assert len(ids)==d and ids[:d-128]==base[:d-128] and 'Zilverbeek is 6714.' in body,(model,d,len(ids))
            data=dict(model=model,messages=messages,max_tokens=limit,temperature=0,seed=61,cache_prompt=True)
            cool()
            z,elapsed,times=stream(root,data)
            t=z['timings'];usage=z['usage'];choice=z['choices'][0]
            text=choice['message']['content']
            count=t['predicted_n']
            assert usage['prompt_tokens']==t['prompt_n']+t['cache_n']==d,(model,d,t)
            assert usage['completion_tokens']==count and 0<count<=limit and text
            digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest()
            with open(tag+'.requests','a') as f:
                print(json.dumps(dict(digest=digest,depth=d,limit=limit,generated=count,tokens=None,text=text)),file=f)
            print(json.dumps(dict(tag=tag,name=name,depth=d,limit=limit,prompt_digest=digest,
                wall=elapsed,deltas=times,timings=t,text=text,stop=choice['finish_reason'],usage=usage)),flush=True)
            print('P25 wide',tag,d,name,count,t['prompt_n'],round(count/elapsed,3),round(1000*times[0],1),file=sys.stderr,flush=True)
