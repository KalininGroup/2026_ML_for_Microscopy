from route import *
from concurrent.futures import ProcessPoolExecutor
old=Hybrid.line
def watch(self,axis,direction):
    left=self.left;p=self.p
    result=old(self,axis,direction)
    trace.append((axis,p,self.p,left-self.left))
    return result
trace=[]
def measure(v):
    Hybrid.line=watch
    a=read(v);mid=len(a)//2
    mat=np.array(MATS['date'][v]);rows=[]
    def frame(p,t):return a[tuple(q+mid for q in p)]
    with gzip.open(P/'results/focus/clean'/(v+'.csv.gz'),'rt')as reader:
        records={(int(r['seed']),tuple(int(r[c])for c in 'zxy')):[r['outcome'],int(r['requests']),int(r['synthetic']),int(r['error']),r['path']]for r in csv.DictReader(reader)if r['rule']=='agreement' and int(r['cap'])==25 and r['split']=='date'}
    for k in (325,326,327):
        net=load(v,'date','full',k)
        for start in cases(v):
            trace.clear()
            result=compare(start,mid-2,frame,net,25,'baseline',mat,route)
            assert result==records[k,start]
            allmove=unchanged=changing=0
            for i,(axis,b,e,paid) in enumerate(trace):
                if i==0 or axis!=0:continue
                if any(nextaxis!=0 and before!=after for nextaxis,before,after,charged in trace[i+1:]):
                    allmove+=paid;unchanged+=paid*(b==e);changing+=paid*(b!=e)
            rows.append((allmove,unchanged,changing))
    return [v,len(rows),*np.mean(rows,axis=0)]
if __name__=='__main__':
    with ProcessPoolExecutor(4)as pool:values=list(pool.map(measure,VOLS))
    with (D/'lazy_potential.csv').open('w',newline='')as f:
        w=csv.writer(f);w.writerow(['volume','n','all','unchanged','changed']);w.writerows(values)
    print(sum(r[1] for r in values),np.array([r[2:]for r in values]).mean(0))

