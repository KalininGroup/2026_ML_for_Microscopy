"""Paired first-action intervention. No score, cache, or later probe substitution."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paths325 import *
from learn import pair, partitions, train, Fast
from efficient import Scope, call, fast, describe, COLS
from native_check import Native, SEMSimulator
from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip,io,traceback
SCHEDULES={'multiH':(1,), 'hybrid':(2,1)}
def recognize(v,a):
    h=width(v)//2
    assert a['arms'].tolist().count('multiH')==1
    assert a['columns'].tolist()==COLS
    return h
def command(pred):
    return -np.clip(np.rint(pred).astype(int),-3,3)
def vec(t):return tuple(map(int,t))

class Swap(Scope):
    def __init__(self,*args,replacement=None):
        super().__init__(*args,trace=True)
        self.replacement=replacement
        self.commands=[]
    def jump(self,origin):
        ref=super().jump(origin)
        if not self.commands:
            assert origin==(0,0,0) and self.n==3
            if self.replacement is not None:ref=self.replacement
        self.commands.append(ref)
        return ref

class NativeSwap(Native):
    def __init__(self,*args,feature=None):
        super().__init__(*args)
        self.special=feature
        self.commands=[]
    def jump(self,origin):
        if not self.commands and self.special is not None:
            assert origin==(0,0,0) and self.n==3
            lo,hi=self.frames[-1,0,0][0],self.frames[1,0,0][0]
            if self.origin[0]<0:lo=self.special
            else:hi=self.special
            j=vec(command(self.reg(pair(lo,hi))))
        else:j=super().jump(origin)
        self.commands.append(j)
        return j

def get_archive(v):
    with np.load(study/'results/episodes'/(v+'.npz'),allow_pickle=False)as f:
        recognize(v,f)
        idx={vec(x):i for i,x in enumerate(f['starts'])}
        reasons=f['reasons'].tolist()
        u=f['results'][f['budgets'].tolist().index(25)]
        names=f['arms'].tolist()
        arms={name:u[names.index(name)] for name in ('multiH','hybrid','multi','search')}
    return idx,reasons,arms
def old_result(archive,start,arm):
    idx,reasons,arms=archive
    a=arms[arm][idx[start]].tolist()
    a[5]=reasons[a[5]]
    return a
def exact(row):return int(row[:3]==[0,0,0] and row[5] not in ('exit','truncated'))
def arrays(v,model):
    with np.load(cache/(v+'.npz'),allow_pickle=False)as data:
        scores,jumps=describe(data,model)
        keys=data['hashes']
        features=data['x']
        assert int(data['h'])==width(v)//2
    return scores['multi'],jumps,keys,features

def writez(p,rows):
    with p.open('xb') as rawf, gzip.GzipFile(fileobj=rawf,mode='wb',mtime=0,filename='') as gf,io.TextIOWrapper(gf,encoding='utf-8',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)

def evaluate(v,model,fast_model,dest):
    h=width(v)//2;m=h+2
    archive=get_archive(v)
    score,jumps,hashes,gridX=arrays(v,model)
    src=inputs/v
    with np.load(src/'probes.npz',allow_pickle=False)as a:
        starts=list(map(vec,a['starts']))
        assert starts==start_list(v) and a['draws'].tolist()==list(draws)
        simfeat=a['features']
        simhash=a['sha256']
    with np.load(ctrl/'features'/(v+'.npz'),allow_pickle=False)as a:
        recorded={vec(q):x for q,x in zip(a['xyz'],a['x'])}
    # Re-extract the original, ordered real input from the independently archived features.
    lo=np.stack([recorded[z-1,x,y] for z,x,y in starts])
    hi=np.stack([recorded[z+1,x,y] for z,x,y in starts])
    positive=np.array([q[0]>0 for q in starts])[:,None]
    descriptors=[pair(lo,hi)]
    for di in draws:
        fake=simfeat[:,di]
        descriptors.append(pair(np.where(positive,lo,fake),np.where(positive,fake,hi)))
    Z=np.stack(descriptors,axis=1)
    assert Z.shape==(len(starts),1+len(draws),32)
    pred=model.predict(Z.reshape(-1,32)).reshape(len(starts),len(draws)+1,3)
    assert np.isfinite(pred).all()
    choices=command(pred)
    assert np.array_equal(choices[:,0],np.array([jumps[q]for q in starts]))
    # Include two extreme and two axial starting positions from each volume in the native check.
    checks={0,len(starts)-1,starts.index((h-1,0,0)),starts.index((1-h,0,0))}
    assert len(checks)==4
    instrument=SEMSimulator(raw,volume_id=v,max_steps=25,open_world_margin=2)
    inner=synth.GridFit.from_npz(src/'inner.npz')
    gi=synth.GridImages(raw,v,cache_size=8)
    renderer=synth.GridSynth(gi,inner,fit_inner=inner)
    first=[];episodes=[];tested=[]
    for i,q in enumerate(starts):
        z,x,y=q
        for sign,feat in [(-1,lo[i]),(1,hi[i])]:
            key=(m+z+sign,m+x,m+y)
            assert np.array_equal(feat,gridX[key])
        # Self-control: insert the original outward descriptor via the identical code path.
        exact_rep=pair(lo[i],hi[i])
        assert np.array_equal(exact_rep,Z[i,0]) and vec(command(fast_model(exact_rep)))==jumps[q]
        old={arm:old_result(archive,q,arm)for arm in archive[2]}
        if i in checks:
            image,meta=renderer.heldout_frame((h if z>0 else -h,x,y),draw=0)
            assert hashed(image)==simhash[i,0].decode() and tuple(meta['source'])==q
            native_feature=image_features(image)
            assert np.array_equal(native_feature,simfeat[i,0])
        for branch in (-1,*draws):
            action=vec(choices[i,branch+1]);target=tuple(a+b for a,b in zip(q,action))
            invalid=int(max(map(abs,target))>m)
            row=dict(volume=v,date=day[v],index=i,z=z,x=x,y=y,draw=branch,jz=action[0],jx=action[1],jy=action[2],
                    end_z=target[0],end_x=target[1],end_y=target[2],invalid=invalid,error=sum(map(abs,target)))
            first.append(row)
            for name,steps in SCHEDULES.items():
                ep=Swap(q,h,25,score,jumps,replacement=action)
                out=call(ep,fast,'learn',steps)
                assert ep.commands[0]==action and ep.path[:3]==[(-1,0,0),(2,0,0),(action[0]-1,*action[1:])]
                assert out[3]<=25 and out[3]==out[4] and out[5]!='truncated'
                if action==jumps[q]:assert out==old[name],(v,i,branch,name,old[name],out)
                if branch==-1:
                    unmodified=Scope(q,h,25,score,jumps,trace=True)
                    control=call(unmodified,fast,'learn',steps)
                    assert control==out==old[name] and unmodified.path==ep.path
                if i in checks and branch in (-1,0):
                    native=NativeSwap(instrument,v,q,h,'multi',fast_model,hashes,feature=native_feature if branch==0 else None)
                    rec=call(native,fast,'learn',steps)
                    final=instrument.stop()
                    assert ep.path==native.path and ep.commands==native.commands and rec==out,(v,branch,i,name,rec,out)
                    assert list(final.final_offset)==out[:3] and final.steps==out[3]
                    assert int(final.success)==exact(out)
                    tested.append(dict(volume=v,index=i,draw=branch,arm=name,outcome=final.outcome,cost=final.steps))
                episodes.append(dict(volume=v,index=i,draw=branch,arm=name,**dict(zip(COLS,out)),hit=exact(out),
                                     base_hit=exact(old[{'multiH':'multi','hybrid':'search'}[name]]),
                                     moves_path=json.dumps(ep.path,separators=(',',':'))))
    assert len(first)==len(starts)*6 and len(episodes)==2*len(first) and len(tested)==16
    writez(dest/(v+'-first.csv.gz'),first);writez(dest/(v+'-episodes.csv.gz'),episodes)
    csvout(dest/(v+'-native.csv'),tested)
    return dict(v=v,n=len(starts),native=len(tested),identity=2*len(starts))
def run_date(d):
    trainset,held=partitions()['day'+d]
    assert held==[v for v in views if day[v]==d]and set(trainset)==set(views)-set(held)
    assert not any(day[v]==d for v in trainset)
    model=train(trainset);model.n_jobs=1
    f=Fast(model)
    done=[]
    for v in held:
        done.append(evaluate(v,model,f,results))
        print(stamp(),v,'validated',flush=True)
    return dict(date=d,train=trainset,test=held,checks=done)
def main():
    from seal import check
    check()
    results.mkdir(exist_ok=False)
    ok=[];failed=[]
    with ProcessPoolExecutor(max_workers=3)as pool:
        tasks={pool.submit(run_date,d):d for d in days}
        for fut in as_completed(tasks):
            try:ok.append(fut.result())
            except Exception:
                failed.append(tasks[fut]);traceback.print_exc()
    assert not failed,failed
    ok.sort(key=lambda t:t['date'])
    assert sum(i['n'] for fold in ok for i in fold['checks'])==3424
    jwrite(results/'verification.json',dict(lock=sha(wd/'protocol.lock.json'),folds=ok,completed=stamp()))
if __name__=='__main__':main()

