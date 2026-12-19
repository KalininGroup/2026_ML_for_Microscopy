from paths325 import *
from collections import defaultdict
# Sequence inputs below use relative steps and measured signals only.
def history(frames,steps):
    obs={};p=(0,0,0)
    top=[-1e20]*3;bottom=[1e20]*3
    for t,f in enumerate(frames):
        if t:p=tuple(a+b for a,b in zip(p,steps[t-1]))
        repeat=p in obs;obs[p]=f
        for i,k in enumerate([17,0,18]):
            top[i]=max(top[i],f[k]);bottom[i]=min(bottom[i],f[k])
        if t<7 and t+1<len(frames):continue
        support=[];margin=[];probes=[]
        for axis in range(3):
            pair=[]
            for d in (-1,1):
                q=list(p);q[axis]+=d;b=obs.get(tuple(q))
                if b is not None:pair.append(b)
            probes.append(len(pair))
            for k in (17,0):
                r=[f[k]-b[k]for b in pair]
                margin.extend([min(r,default=0.),max(r,default=0.)])
        movement=[t+1,len(obs),int(repeat),*probes]
        texture=[f[17],f[0],f[18],*[(f[j]-f[j+1])**2+(f[j+2]-f[j+3])**2 for j in (1,5,9,13)]]
        trajectory=[top[i]-f[k]for i,k in enumerate((17,0,18))]+[f[k]-bottom[i]for i,k in enumerate((17,0,18))]+margin
        yield [*movement,*texture,*trajectory]
def observations(s,steps,a):
    h=len(a)//2;p=s;frames=[];labels=[]
    for i in range(len(steps)+1):
        if i:p=tuple(u+v for u,v in zip(p,steps[i-1]))
        if max(map(abs,p))>h:break
        frames.append(a[tuple(u+h for u in p)])
        labels.append(int(not any(p)))
    return list(history(frames,steps)),labels[7:] or labels[-1:]
def extract(v):
    out=R/'feat'/v;out.mkdir()
    a=read(v)
    cache={};X=[];y=[];rows=[]
    with gzip.open(R/'paths'/f'{v}.csv.gz','rt')as f:
        for i,r in enumerate(csv.DictReader(f)):
            if not (r['arm']=='agreement' or (r['arm']=='plain' and r['split']=='date' and r['cap']=='25')):continue
            s=tuple(int(r[c])for c in 'zxy')
            key=(s,r['path'])
            if key not in cache:
                x,labels=observations(s,decode(r['path']),a)
                assert len(x)==len(labels) and int(x[-1][0])+int(r['exit'])==int(r['requests'])
                cache[key]=len(X),len(x)
                X.extend(x);y.extend(labels)
            start,count=cache[key]
            rows.append([i,start,count,int(r['arm']=='plain')])
    for key,arr,dtype in [('X',X,np.float32),('y',y,np.uint8),('index',rows,np.int32)]:
        np.save(out/(key+'.npy'),np.array(arr,dtype=dtype),allow_pickle=False)
    return v,len(X)
if __name__=='__main__':
    locked()
    (R/'feat').mkdir()
    with ProcessPoolExecutor(6)as pool:
        for item in pool.map(extract,VOLS):print(item,flush=True)

