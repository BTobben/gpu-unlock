"""Estimate one complete weight and KV traversal. No measured DRAM counters."""
import ctypes as c,json
cu=c.CDLL('libcuda.so.1')
assert cu.cuInit(0)==0
gpu=c.c_int()
assert cu.cuDeviceGet(c.byref(gpu),0)==0
def attr(key):
    v=c.c_int()
    assert cu.cuDeviceGetAttribute(c.byref(v),key,gpu)==0
    return v.value
bits=attr(37);khz=attr(36)
peak=bits/8*2*khz*1000
weights=28*(2*3584*3584+2*3584*512+3*3584*18944)*18//32+152064*3584*210//256
report=dict(bus_bits=bits,clock_khz=khz,peak_GBs=peak/1e9,weight_bytes=weights)
for depth in (8192,16384):
    kv=28*2*512*2*depth
    report[depth]=dict(kv_bytes=kv,GBs_for_50=(weights+kv)*50/1e9,pct_of_peak=(weights+kv)*50/peak*100)
print(json.dumps(report,indent=2))
