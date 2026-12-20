"""Check the archived counterexample without reusing its data in performance results."""
import json,re,os
from pathlib import Path
if not __debug__:raise SystemExit('Run Python without optimization')
o=Path(os.environ['O'])
def check():
    def read(base,name):
        return json.loads((base/name).read_text())
    archive=o/'regression'
    info=read(archive,'extension.json')
    assert info['phase30']==info['initial'] and info['stock']==info['phase31']
    stock=read(o,'checks/q4-stock-chat-fine.trace.json')
    def requests(base,tag):
        return list(map(json.loads,(base/f'checks/{tag}.requests').read_text().splitlines()))
    reference=requests(o,'q4-stock-chat-fine')
    for key,base,tag in [('stock',o,'q4-stock-chat-fine'),('phase31',o,'q4-p31-chat-fine'),
                         ('phase30',archive/'phase30','q4-p30-chat-fine'),('initial',archive/'initial','q4-p31-chat-fine')]:
        v=read(base,f'checks/{tag}.trace.json')
        r=requests(base,tag)
        assert v['tag']==tag and v['rows']==232 and v['finite']
        assert len(r)==67 and [x['digest'] for x in r]==[x['digest'] for x in reference]
        assert r[34]['depth']==9216 and r[34]['tokens']==[info[key]['top_9216']]
        log=(base/'checks/runtime.txt').read_text().split(tag+'\n')[1]
        sizes=re.findall(r'prompt eval time =\s+[0-9.]+ ms /\s+(\d+) tokens',log)
        assert int(sizes[34])==info[key]['fresh']
        assert sum(x['equal_rows'] for x in v['requests'])==info[key]['equal']==v['equal_rows']
        if key in ('stock','phase31'):
            assert v['identical'] and v['sha256']==stock['sha256'] and r==reference
            assert info[key]['fresh']==1028 and info[key]['first'] is None
        else:
            assert v['equal_rows']==124 and not v['identical'] and info[key]['fresh']==1152
            assert v['requests'][:34]==stock['requests'][:34] and info[key]['first']==124
            assert v['requests'][34]['max_abs']==info[key]['max_error_9216']>0
            assert r[34]['tokens']!=reference[34]['tokens']
    return info
if __name__=='__main__':print(check())
