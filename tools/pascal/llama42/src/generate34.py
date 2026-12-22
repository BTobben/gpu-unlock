"""Generate b13525 overrides for the pinned GGUFs. No change of weight types."""
from pathlib import Path
src=Path(__file__).parent
def edit(s,a,b,n=1):
    assert s.count(a)==n,(a,s.count(a))
    return s.replace(a,b)
def save(p,t):Path(p).write_text(t)
# Qwen3.5-2B has 18 recurrent layers in 24, 16 value heads and 6144 history channels.
size=28+18*(24+4*(3*6144+16*128*128))
s=(src/'capture31.cuh').read_text()
for a,b in [('8192','6144'),('S31=32*','S31=16*'),('L31=24','L31=18'),('0,0,32};','0,0,24};'),
            ('heads!=32','heads!=16'),('dim3(32,count31)','dim3(24,count31)'),('52691548',str(size)),('48 payloads','36 payloads')]:
    assert a in s,a
    s=s.replace(a,b)
save('capture34.cuh',s)
save('gdn34.cu',edit(Path('gdn31.cu').read_text(),'capture31.cuh','capture34.cuh'))
# The 2B edit sweep rejected the generic schedule. Only reuse the
# 72-token cut (52 + 4 fresh inputs). Any shorter common prefix uses
# the unmodified checkpoint, including when a partial refresh is needed.
server=edit(Path('server31.cpp').read_text(),'52691548',str(size),2)
server=edit(server,'if(shared<n)continue;','if(n!=72 || shared<n)continue;')
save('server34.cpp',server)
# Decode grid is eight Q heads. Preserve upstream split count and ordered FP32 combine.
s=(src/'decode32.cu').read_text()
for a,b in [('256,1,16','256,1,8'),('256,len,4','256,len,2'),('256,16,1','256,8,1'),('4096','2048'),('16384','8192')]:
    assert a in s
    s=s.replace(a,b)
save('decode34.cu',s)
common=edit(Path('common32.cuh').read_text(),'reduce32<<<16,','reduce32<<<8,')
save('common34.cuh',common)
# The 16K launch permutes work over KV heads. A group of four would map
# the last two tiles outside a model with just two KV heads.
tile=edit(Path('tile32.cuh').read_text(),'common32.cuh','common34.cuh')
save('tile34.cuh',edit(tile,'order28==8) ? 4 : 1;', 'order28==8) ? 2 : 1;'))
save('launch34.cuh',edit((src/'launch32.cuh').read_text(),'tile32.cuh','tile34.cuh'))
save('decode34.cu',edit(s,'launch32.cuh','launch34.cuh'))
# Tokenizer: reuse only full words AFTER the model-specific pretokenizer. No
# assumption that a digit ends a word outside Qwen3.5.
t=Path('bpe22.cpp').read_text()
a='tok_pre==LLAMA_VOCAB_PRE_TYPE_QWEN35 || tok_pre==LLAMA_VOCAB_PRE_TYPE_QWEN2'
save('words34.cpp',edit(t,a,a+' || tok_pre==LLAMA_VOCAB_PRE_TYPE_LLAMA3 || tok_pre==LLAMA_VOCAB_PRE_TYPE_SMAUG || tok_pre==LLAMA_VOCAB_PRE_TYPE_TEKKEN || tok_pre==LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3'))
