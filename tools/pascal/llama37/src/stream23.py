"""Measure the first nonempty text delta and the entire local SSE response."""
import time,json,urllib.request as web

def stream(root,data):
    data=dict(data,stream=True,stream_options={'include_usage':True})
    times=[];parts=[];stop=usage=timings=None;done=False
    t0=time.monotonic()
    req=web.Request(root+'/v1/chat/completions',data=json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    with web.build_opener(web.ProxyHandler({})).open(req,timeout=240) as r:
        assert 'text/event-stream' in r.headers['Content-Type']
        for line in r:
            if not line.startswith(b'data:'):continue
            chunk=line[5:].strip()
            if chunk==b'[DONE]':
                done=True
                break
            item=json.loads(chunk)
            for choice in item['choices']:
                content=choice['delta'].get('content')
                if content:
                    times.append(time.monotonic()-t0)
                    parts.append(content)
                if choice.get('finish_reason'):stop=choice['finish_reason']
            if item.get('usage'):usage=item['usage']
            if item.get('timings'):timings=item['timings']
    total=time.monotonic()-t0
    import os
    if path:=os.getenv('P33_CLOCK'):
        end=time.time_ns()
        with open(path,'a') as f:print(end-round(total*1e9),end,file=f)
    assert done and usage and stop and timings and parts and 0<times[0]<=times[-1]<=total
    return dict(choices=[dict(message=dict(content=''.join(parts)),finish_reason=stop)],usage=usage,timings=timings),total,times
