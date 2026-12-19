"""Replay a policy from the measured feature grids. Does not modify saved evidence."""
from pathlib import Path
import sys,os,gzip,csv,argparse
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
for env in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[env]='1'
from focus_eval import read,load,cases,np,json,W,VOLS,mag,run,decode,arms
import trials,train_stop

def evaluate(v,args):
    s,k,c,rule=args.split,args.seed,args.cap,args.rule
    family='efficiency' if rule in trials.RULES and rule!='combined' else 'focus'
    if s=='dual'and v not in mag:raise SystemExit('Missing magnification on '+v)
    if (s,k,c)not in trials.PLAN or (family=='focus'and rule not in arms(s,k,c)):raise SystemExit('No archived result for these settings')
    base=ROOT/'results'/family/'clean'/(v+'.csv.gz')
    data=read(v);m=len(data)//2
    model=load(v,s,'full',k)
    mat=np.array(json.loads((W/'align.json').read_text())[s][v])
    if family=='efficiency':gate=train_stop.trust_model(v,s)
    def frame(p,t):return data[p[0]+m,p[1]+m,p[2]+m]
    with gzip.open(base,'rt')as f:
        ref={tuple(int(a[x])for x in 'zxy'):a for a in csv.DictReader(f)if a['rule']==rule and a['split']==s and int(a['seed'])==k and int(a['cap'])==c}
    starts=cases(v)
    assert len(ref)==len(starts)
    n=hits=cost=0
    for i,start in enumerate(starts):
        if args.start and tuple(args.start)!=start:continue
        coin=10000000*k+10000*VOLS.index(v)+i
        if family=='focus':r=run(start,m-2,frame,model,c,rule,mat,coin)
        else:r=trials.trace(start,m-2,frame,model,c-int(rule=='fixed'),'combined'if rule=='fixed'else rule,gate)[0]
        a=ref[start]
        assert [r[0],r[1],r[2],r[3],r[4]]==[a['outcome'],int(a['requests']),int(a['synthetic']),int(a['error']),a['path']],(v,rule,start)
        n+=1;hits+=r[0]=='success';cost+=r[1]
        if args.start:
            pos=np.array(start)
            print('Request 1',tuple(map(int,pos)))
            for j,d in enumerate(decode(r[4]),2):
                pos+=d
                print('Request',j,'move',d,'new offset',tuple(map(int,pos)))
            print(r[0])
    if not n:raise SystemExit('Start outside the recorded volume')
    print(v,rule,n,'verified paths',hits,'exact',round(cost/n,3),'mean requests',flush=True)
    return hits/n,cost/n

if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    a=argparse.ArgumentParser()
    a.add_argument('--volume',default='vol_14')
    a.add_argument('--start',type=int,nargs=3,metavar=('FOCUS','X','Y'))
    a.add_argument('--cap',type=int,default=25)
    a.add_argument('--seed',type=int,default=325)
    a.add_argument('--rule',default='agreement')
    a.add_argument('--split',choices=['date','volume','dual'],default='date')
    args=a.parse_args()
    if args.volume!='all'and args.volume not in VOLS:raise SystemExit('Use vol_01 through vol_40 or all')
    selected=[v for v in VOLS if args.split!='dual'or v in mag]if args.volume=='all'else[args.volume]
    means=np.mean([evaluate(v,args)for v in selected],axis=0)
    print('Volume mean',means)

