"""A separate text-only OpenAI chat workload. No response cache or replay."""
import hashlib,json,time,sys
def exercise(tag,post,tok,prompt,prefix,template,questions,infer,cool):
    # The detached user body is retokenized through the configured chat template.
    before,after=template.split('<<<CORPUS_SLOT>>>')
    start=len(tok(before))
    # Splicing facts can split a BPE unit. Normalize the shared background
    # once through precisely the same text tokenizer as the chat endpoint.
    prefix=tok(before+post('/detokenize',dict(tokens=prefix[start:17000]))['content'])
    assert len(prefix)>16384 and prefix[:start]==tok(before)
    intro=before.split('<|im_start|>user\n')[1]
    end=after.split('<|im_end|>')[0]
    long='Schrijf in ongeveer 1100 woorden een doorlopend verhaal over een restaurateur die in een oude vuurtoren een dagboek vindt. Beschrijf zijn werk en de omgeving, en laat de gebeurtenissen in de loop van een winter veranderen.'
    old=0
    for d in (8192,16384):
        for stop in range(old+1024,d+1,1024):infer(prefix[:stop],1)
        old=d
        for name in ['nl','verhaal','night','lang']:
            question=long if name=='lang' else questions[name]
            n=512 if name=='lang' else 128
            cut=d-len(tok(after.replace('<<<QUESTION_SLOT>>>',question)))
            for _ in range(10):
                excerpt=post('/detokenize',dict(tokens=prefix[start:cut]))['content']
                content=intro+excerpt+end.replace('<<<QUESTION_SLOT>>>',question)
                ids=tok(prompt(content))
                if len(ids)==d:break
                cut+=d-len(ids)
            assert len(ids)==d and ids[:d-128]==prefix[:d-128]
            data=dict(model='q4',messages=[dict(role='user',content=content)],max_tokens=n,
                      temperature=0,seed=61,stream=False,cache_prompt=True)
            cool(55 if name=='lang' else 67)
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
                wall=elapsed,timings=t,text=text,stop=choice['finish_reason'],usage=usage)),flush=True)
            print('P21 chat',tag,d,name,count,t['prompt_n'],round(count/elapsed,3),file=sys.stderr,flush=True)
