import sys,platform,time,json,os
from pathlib import Path
import cv2,pandas as pd
from threadpoolctl import threadpool_limits
from inference import *
def timed(f):
    f()
    xs=[]
    for _ in range(7):
        t=time.perf_counter();f();xs.append((time.perf_counter()-t)*1000)
    return xs
def processor():
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as k:
            return winreg.QueryValueEx(k,'ProcessorNameString')[0].strip()
    except (ImportError,OSError):return platform.processor()
paths,regs=layout(sys.argv[1])
out=Path(sys.argv[2] if len(sys.argv)>2 else 'timing')
out.mkdir(exist_ok=True,parents=True)
rows=[]
def log(name,k,fn):
    for i,t in enumerate(timed(fn)):
        rows.append(dict(task=name,id=k,run=i,ms=t))
with threadpool_limits(limits=1):
 for hold in sorted(set(r['specimen'] for r in regs.values())):
    tr=sorted(k for k in regs if regs[k]['specimen']!=hold)
    train=prepare(paths,tr)
    B,C=fit(train,17)
    log('train_B_C',hold,lambda:fit(train,17))
    for k in sorted(set(regs)-set(tr)):
        bse,se=[image(paths,k,v) for v in ('bse_low','se_low')]
        x,(branch,*_)=decision(B,bse)
        log('base',k,lambda:base(bse))
        log('A_B_rule',k,lambda:decide_ab(B,x))
        log('decision',k,lambda:decision(B,bse))
        log('extra_C',k,lambda:extra(C,x,se))
        if branch=='Cpair':selected=k
    print(hold,flush=True)
r=pd.DataFrame(rows)
r.to_csv(out/'timing_raw.csv',index=False)
tt=r.groupby(['task','id']).ms.quantile([.25,.5,.75]).unstack()
tt.columns=['p25','median','p75']
tt['iqr']=tt.p75-tt.p25
tt.to_csv(out/'timing_by_id.csv')
def stats(v):
    a,b,c=np.percentile(v,[25,50,75])
    return dict(n=len(v),median=b,q25=a,q75=c,iqr=c-a,max=max(v))
report={k:stats(v['median']) for k,v in tt.groupby(level=0)}
report['selected_C']=stats(r.query("task=='extra_C' and id==@selected").ms)
report.update(selected=selected,cpu=processor(),threads=1,opencv=cv2.__version__,python=platform.python_version(),seed=17,unit='ms',runs=7,warmup=1,rule=RULE.code())
(out/'timing.json').write_text(json.dumps(report,indent=2))
print(report)
