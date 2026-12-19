"""Replay a measured start. Explain the first jump and expose reference data only after stopping."""
from pathlib import Path
import sys,os,math,csv,gzip,json,argparse
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'code'))
for env in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[env]='1'
from focus_eval import read,load,cases,np,W,VOLS,decode,run
from focus_first import anis
from increment import predict,sign

def explain(v,start,seed):
    h=max(i for i,j,k in cases(v))
    if max(map(abs,start))>h:raise ValueError(f'Use initial offsets in [-{h}, {h}]')
    model=load(v,'date','full',seed)
    matrix=np.array(json.loads((W/'align.json').read_text())['date'][v])
    source=read(v)
    def frame(p,t):return source[tuple(k+h+2 for k in p)]
    # Only the environment sees the absolute start. Rerun the unmodified policy first.
    res=run(start,h,frame,model,25,'agreement',matrix,0)
    with gzip.open(root/'results/focus/clean'/(v+'.csv.gz'),'rt')as f:
        record=next(a for a in csv.DictReader(f) if a['split']=='date'and a['cap']=='25'and a['rule']=='agreement' and int(a['seed'])==seed and tuple(int(a[c])for c in 'zxy')==start)
    assert record['path']==res[4] and record['outcome']==res[0] and int(record['requests'])==res[1]
    actions=decode(res[4])
    pos=start
    print('Observed walk from initial setting. Relative grid steps. Scores are in log units.')
    print('Request   Command     Relative position     Search score    Return score')
    obs={};shown=False
    for i,d in enumerate([(0,0,0)]+actions):
        rel=tuple(a-b for a,b in zip(pos,start))
        if not shown and d[1:]!=(0,0):
            shown=True
            a,b=(tuple([rel[0]+j,*rel[1:]])for j in (-1,1))
            if a in obs and b in obs:
                optical=(anis(obs[b])-anis(obs[a]))@matrix
                net=predict(model,np.concatenate([obs[q][1:]-obs[rel][1:]for q in (a,b)]))
                print('At the focus peak, decisions before the local sweep')
                for j,axis in enumerate(('X','Y')):
                    move=int(np.rint(np.clip(net[j+1],-2,2)))
                    s=sign(optical[j])or 1
                    status='no jump'if not move else 'approve'if s==sign(move)else 'veto'
                    print(f'  Stig {axis}   neural {net[j+1]:+.3f} -> {move:+d}   optical {s:+d}   {status}')
                print('A veto skips the initial jump. The following local search can still probe this axis.')
        pos=tuple(x+y for x,y in zip(pos,d))
        cmd='start'if not i else next(f'{label} {z:+d}'for label,z in zip(('focus','X','Y'),d)if z)
        if max(map(abs,pos))>h+2:
            print(f'{i+1:>5}     {cmd:<10}  exit, no frame');break
        rel=tuple(a-b for a,b in zip(pos,start))
        val=frame(pos,i);obs[rel]=val
        print(f'{i+1:>5}     {cmd:<10} {str(rel):>16}       {val[17]:9.4f}       {val[0]:9.4f}')
    print('Evaluator only, after replay')
    print(v,'seed',seed,'initial offset',start,'final offset',pos,res[0],res[1],'requests',res[2],'simulated frames')
    if res[0]=='wrong_stop'and max(map(abs,pos))<h+2:
        neighbours=[frame(tuple(x+(d if j==k else 0)for j,x in enumerate(pos)),0)[17]for k in range(3)for d in (-1,1)]
        print('Strict local peak in the search score',bool(max(neighbours)<frame(pos,0)[17]))
if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    a=argparse.ArgumentParser()
    a.add_argument('--volume',default='vol_14',choices=VOLS)
    a.add_argument('--start',type=int,nargs=3,default=[2,0,0])
    a.add_argument('--seed',type=int,choices=[325,326,327],default=325)
    args=a.parse_args()
    explain(args.volume,tuple(args.start),args.seed)

