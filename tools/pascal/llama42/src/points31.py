"""Audit checkpoint selection, tensor restoration and kernel dispatch."""
import re
from fine31 import offsets
def cuts(tag):
    return (16,32,40,48,52,56,60,64,68,72,80,88) if '-p33-' in tag else (16,32,48,56,64,72,80,88)
def check_layout(log,tag,size,groups,four,checked,floats):
    # A refused packing allocation leaves the layer in its original layout.
    # Account for the exact bytes and for every affected audit column.
    hooks=re.findall(r'P20 calls q4=(\d+) q6=(\d+) q8=(\d+) copies=(\d+) bytes=(\d+) skips=(\d+)',log)
    q4,q6,q8,copies,packed,skips=map(int,one(hooks))
    assert q8==0 and copies==173 and size==packed
    full=2332231680
    shapes={(0,0)}
    assert 0<=skips<=12
    for _ in range(skips):
        shapes={(b+k*m*18//32,n+m) for b,n in shapes for k,m in
                ((2560,1024),(2560,4096),(2560,8192),(2560,9216),(4096,2560),(9216,2560))
                if b+k*m*18//32<=full-size}
    missing={n for b,n in shapes if b==full-size}
    assert missing,(tag,skips,size)
    if tag.endswith('-fine'):heads,per_weight=170,102
    elif tag.endswith('-boundary'):heads,per_weight=99,53
    elif '-mix' in tag:heads,per_weight=68,34
    else:heads,per_weight=50,22
    assert q4==(168-skips)*per_weight+4*heads and q6==heads,(tag,q4,q6,skips)
    if tag.endswith('-clean'):
        assert checked==floats==0
    else:
        assert four==checked and floats in {1307136+4141056*groups-n*(1+4*groups) for n in missing},(tag,missing,floats)
    assert four==groups*(168-skips),(tag,four,groups)

def points31(log,tag):
    CUTS=cuts(tag)
    clean=tag.endswith('-clean')
    mix='-mix' in tag
    boundary=tag.endswith('-boundary')
    fine=tag.endswith('-fine')
    overlap=([0,31,32,63,64,96,123,64,32] if boundary else list(offsets) if fine else
             [53,33,33,56,66]+([69,72,72] if mix else []))
    def matches(pattern):
        return [tuple(map(int,x)) for x in re.findall(pattern,log)]
    graph=matches(r'P31 base=(\d+) shared=(\d+) skip=(\d+) gpu=(\d+) refresh=(\d+)')
    assert [(b,c) for b,c,n,g,r in graph]==[(b,c) for b in (8064,16256) for c in overlap],(tag,graph)
    plans=[(b,c,n) for b,c,n,g,r in graph]
    # Independent reference schedule. For each edit maintain the exact set
    # of changed IDs in every snapshot. A change at k leaves [0,k) intact.
    expected=[]
    publishes=[]
    for base in (8064,16256):
        edits_here=set()
        held={k:frozenset() for k in CUTS}
        for j,c in enumerate(overlap):
            if j==0 or (boundary and j==7):
                publishes.append((base,0,1))
                edits_here.clear()
                held={k:frozenset() for k in CUTS}
            possible=[k for k in CUTS if k<=c]
            valid=[k for k in possible if held[k]=={x for x in edits_here if x<k}]
            skip=max(valid,default=0)
            refresh=not skip or skip<max(possible,default=0)
            expected.append((base,c,skip,int(refresh)))
            if boundary or fine:
                if c in edits_here:edits_here.remove(c)
                else:edits_here.add(c)
            if refresh:
                publishes.append((base,skip,1))
                for k in CUTS:
                    if k>skip:held[k]=frozenset(x for x in edits_here if x<k)
    assert [(b,c,n,r) for b,c,n,g,r in graph]==expected,(tag,graph,expected)
    loads,writes,reads,checked,header=one(matches(r'P31 loads=(\d+) writes=(\d+) reads=(\d+) checked=(\d+) header=(\d+)'))
    assert loads==sum(n>0 for b,c,n in plans) and checked==(0 if clean else loads)
    assert reads==sum(g for b,c,n,g,r in graph) and reads+writes<=loads
    if '-host-' in tag:assert writes==reads==header==0
    else:assert writes>0 and 0<header<1<<20
    # The GPU slot is bound to the same point and checkpoint owner.
    previous=None
    for b,c,n,g,r in graph:
        assert n in (0,*CUTS) and n<=c and g in (0,1) and r in (0,1)
        if g:assert previous==(b,n) and n>0
        if n>0:previous=(b,n)
    copies=matches(r'P31 published base=(\d+) after=(\d+) complete=(\d+)')
    captures=matches(r'P31 n=(\d+) conv=(\d+) state=(\d+) ready=(\d+)')
    assert all(ok==1 and delta in (0,*CUTS[:-1]) and base in (8064,16256) for base,delta,ok in copies)
    assert copies==publishes,(copies,publishes)
    assert captures==[(124-d,24,24,1) for b,d,ok in copies]
    start,complete,waits=one(matches(r'P31 snapshots=(\d+) complete=(\d+) waits=(\d+)'))
    assert start==complete==len(captures)>0 and waits<=complete
    assert 'P31 rejected' not in log and 'P31 restore mismatch' not in log
    saved=[(k,b,1) for b,d,ok in copies for k in CUTS if k>d]
    hits,misses=one(matches(r'P27 attention hits=(\d+) misses=(\d+)'))
    assert hits==8*len(plans) and misses==0
    counts=one(matches(r'P28 tiles ref=(\d+) transpose=(\d+) pair=(\d+) group=(\d+) checked=(\d+) floats=(\d+)'))
    pair=8*sum(b==8064 or n==32 for b,c,n in plans)
    assert counts[:4]==(0,0,pair,hits-pair)
    avoided=sum(n for b,c,n in plans)
    assert counts[4:]==((0,0) if clean else (hits,8*(124*len(plans)-avoided)*4096))
    deferred=matches(r'P29 deferred base=(\d+) bytes=(\d+)')
    assert not deferred  # Preserve native extension behavior at -4.
    size,four,checked4,floats=one(matches(r'P29 packed=(\d+) four=(\d+) checked=(\d+) floats=(\d+)'))
    extra=len(re.findall(r"prompt eval time =.*? ms /\s+1028 tokens",log))
    groups=(44 if boundary else 16+2*len(overlap))+extra
    check_layout(log,tag,size,groups,four,checked4,floats)
    return dict(plans=plans,events=graph,loads=loads,writes=writes,reads=reads,restore_checks=checked,
                header=header,saved=saved,tiles=hits,avoided=avoided,snapshots=len(saved),batches=complete,
                waits=waits,dispatch=counts[:4],checked=counts[4],floats=counts[5],deferred=len(deferred),
                packed=size,four=four,mat_checked=checked4,mat_values=floats)
def one(rows):
    assert len(rows)==1,rows
    return rows[0]
