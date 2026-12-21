"""A separate text-only OpenAI chat workload. No response cache or replay."""
import hashlib,json,time,sys
def exercise(tag,post,tok,prompt,prefix,template,questions,infer,cool,size_question,root):
    # The detached user body is retokenized through the configured chat template.
    before,after=template.split('<<<CORPUS_SLOT>>>')
    start=len(tok(before))
    # Splicing facts can split a BPE unit. Normalize the shared background
    # once through precisely the same text tokenizer as the chat endpoint.
    prefix=tok(before+post('/detokenize',dict(tokens=prefix[start:17000]))['content'])
    assert len(prefix)>16384 and prefix[:start]==tok(before)
    intro=before.split('<|im_start|>user\n')[1]
    end=after.split('<|im_end|>')[0]
    questions['kort']='Leg in eenvoudig Nederlands uit waarom de lucht op een zonnige dag blauw is. Geef twee voorbeelden.'
    questions['medium']='Write a short paragraph describing how a young tree survives its first winter in the forest. Use a friendly tone.'
    from stream23 import stream
    old=0
    for d in (8192,16384):
        for stop in range(old+1024,d+1,1024):infer(prefix[:stop],1)
        old=d
        cases=[('nl',128),('verhaal',128),('night',128),('kort',32),('medium',64)]
        if '-mix' in tag:
            questions.update(birds='Explain in about two hundred words why migratory birds often travel in groups.',
                             wolken='Beschrijf in ongeveer tweehonderd woorden hoe een wolk ontstaat boven zee.',
                             sneeuw='Erkläre in zweihundert Wörtern, warum Schnee Geräusche dämpft.')
            cases=[('nl',32),('verhaal',64),('night',32),('kort',64),('medium',32),
                   ('birds',64),('wolken',32),('sneeuw',64)]
        for name,n in cases:
            question=questions[name]
            cut=d-len(size_question(after.replace('<<<QUESTION_SLOT>>>',question)))
            for _ in range(10):
                excerpt=post('/detokenize',dict(tokens=prefix[start:cut]))['content']
                content=intro+excerpt+end.replace('<<<QUESTION_SLOT>>>',question)
                ids=size_question(prompt(content))
                if len(ids)==d:break
                cut+=d-len(ids)
            assert len(ids)==d and ids[:d-128]==prefix[:d-128]
            data=dict(model=tag.split('-')[0],messages=[dict(role='user',content=content)],max_tokens=n,
                      temperature=0,seed=61,stream=False,cache_prompt=True)
            cool()
            if '-sse-' in tag or not tag.endswith('-clean'):
                z,elapsed,times=stream(root,data)
            else:
                times=[]
                t0=time.monotonic()
                z=post('/v1/chat/completions',data)
                elapsed=time.monotonic()-t0
            t=z['timings'];usage=z['usage'];choice=z['choices'][0]
            text=choice['message']['content']
            count=t['predicted_n']
            assert usage['prompt_tokens']==t['prompt_n']+t['cache_n']==d
            assert usage['completion_tokens']==count and 1<count<=n and text
            digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest()
            with open(tag+'.requests','a') as f:
                print(json.dumps(dict(digest=digest,depth=d,limit=n,generated=count,tokens=None,text=text)),file=f)
            print(json.dumps(dict(tag=tag,name=name,depth=d,limit=n,prompt_digest=digest,
                wall=elapsed,deltas=times,timings=t,text=text,stop=choice['finish_reason'],usage=usage)),flush=True)
            print('P23 chat',tag,d,name,count,t['prompt_n'],round(count/elapsed,3),round(1000*times[0],1) if times else '-',file=sys.stderr,flush=True)
