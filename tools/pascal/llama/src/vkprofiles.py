from measure import *
# One setting per process, same Vulkan binaries. These are backend hints.
params={'vulkan':{},'graphics':{'GGML_VK_ALLOW_GRAPHICS_QUEUE':'1'},'submit512':{'GGML_VK_MAX_NODES_PER_SUBMIT':'512'}}
for i,seq in enumerate(['vulkan graphics submit512','graphics submit512 vulkan','submit512 vulkan graphics'],1):
    for w in seq.split():bench(f'vk-{i}-{w}','vulkan',params[w],n=64,r=2)
