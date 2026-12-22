"""One authoritative dispatch table, shared by the launcher and API trials."""
import sys
QW=('q2','q4','k4','k5','q8','q9')
OTHER=('lfm25','lfm3','gemma','ministral','llama1','smol3')
def modules(key):
    if key not in QW+OTHER:raise ValueError(key)
    if key=='q4':
        # The reference already has these kernels. Keep the validated phase-32 path.
        return 'fuse31 gdn31 server31 decode32 attention31 bpe23 extra4 q4phase32 pick20 graphs'.split()
    if key in QW:
        parts=('gdn34 server34 decode34' if key=='q2' else 'gdn31 server31 decode32').split()
        parts+=['attention31','bpe23']
        if key!='q8':parts.append('matrix34')
        return parts+['pick20','graphs']
    parts=['portable33']
    if key!='gemma':parts.append('words34')
    return parts+['matrix34','graphs']
if __name__=='__main__':print(':'.join('./'+x+'.so' for x in modules(sys.argv[1])))
