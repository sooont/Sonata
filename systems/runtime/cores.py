import os, time
from pathlib import Path
def load():
    out={}
    for l in Path('/proc/stat').read_text().splitlines():
        f=l.split()
        if not f[0].startswith('cpu') or not f[0][3:].isdigit():continue
        a=list(map(int,f[1:9]))
        out[int(f[0][3:])]=(sum(a),a[3]+a[4])
    return out
def choose(n=96):
    x=load()
    time.sleep(1.4)
    y=load()
    busy={i:1-(y[i][1]-x[i][1])/max(y[i][0]-x[i][0],1) for i in x}
    avail=set(os.sched_getaffinity(0))
    groups=[]
    for node in [1,0]:
        ccd=[sorted([i for i in range(start,start+8) if i in avail and busy[i]<.12],key=lambda i:(busy[i],i)) for start in range(node*96,node*96+96,8)]
        flat=[xs[k] for k in range(8) for xs in ccd if len(xs)>k]
        if len(flat)<n//2:raise RuntimeError(f'not enough idle physical cores: node {node} has {len(flat)}, requested {n//2}')
        groups.append(flat[:n//2])
    ids=[i for pair in zip(*groups) for i in pair]
    assert len(ids)==n and len(set(ids))==n
    return ids
if __name__=='__main__':
    import sys
    print(' '.join(map(str,choose(int(sys.argv[1])))))
