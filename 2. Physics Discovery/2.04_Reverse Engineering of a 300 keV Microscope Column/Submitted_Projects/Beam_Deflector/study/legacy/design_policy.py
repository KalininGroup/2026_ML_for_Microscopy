"""Local two-direction experiment design for the downstream 36 parameters."""
from common import NOM, BASE,read,official
import numpy as np, paired as D
from acquire3 import schedule,lens
from calibration.apply import variants,finalize
from sourcefit import vector
from study_blank import solve
from copy import deepcopy
factors=read(BASE/'calibration/factors.json')
weights=np.array([factors['width_factors'][e] for e,k in D.KEYS])
def params(doc):
    x={e:{k:p[0] for k,p in row.items()} for e,row in doc['estimates'].items()}
    return (np.array([x[e][k] for e,k in D.KEYS])-D.MEAN)/D.ST,vector(x)
def calibrated(doc):
    result=variants(doc,factors)['width']
    finalize(result,NOM)
    return result
def candidate(i,b,d,a,j):
    return [dict(kind="paired",j=j,sign=sign,i=i,b=b,d=d,a=a,br=False,c1=1.,c2=1.,s1=1,s2=1) for sign in (1,-1)]
def options():
    c=[]
    # Only coil/lens orders validated in the matched experiment.
    for i in range(1,7):
        for d in range(2 if i<=2 else 4):
            for b in {1:[.075,.126,.15],2:[.16,.275,.365],3:[.15,.25,.30],4:[.15,.25,.30],5:[.15,.25,.30],6:[.15,.25,.30]}[i]:
                c.append(candidate(i,b,d,9.,102+len(c)))
    return c
def mock(pair,q,pupil):
    out=[]
    for r in pair:
        row=[r[k] for k in ['i','b','d','a','sign','br']]+[0.,0.,0.]
        row=np.array(row,float)
        row[6:]=D.ray(D.MEAN+D.ST*q,row,pupil,True)
        out.append(row)
    return np.array(out)
def build(frames,q,s,cap=4):
    pupil=D.pupil(frames,s)
    J=D.jacobian(q,D.layout(frames)[1],pupil,True)
    cov=np.linalg.inv(J.T@J)
    if not np.isfinite(cov).all():raise ArithmeticError('nonfinite covariance')
    blocks={}
    for pair in options():
        a=mock(pair,q,pupil)
        if np.max(np.abs(a[:,6:8]))+2*a[:,8].max()>21:continue
        blocks[pair[0]['j']]=(pair,D.jacobian(q,a,pupil,True)[:6])
    def objective(C): return float(weights@np.sqrt(np.maximum(np.diag(C),0)))
    selections=[]
    for j in range(cap):
        def improvement(k):
            H=blocks[k][1]
            R=cov@H.T
            V=cov-R@np.linalg.solve(np.eye(6)+H@R,R.T)
            return objective(cov)-objective(V),k,V
        score,key,V=max(map(improvement,blocks),key=lambda p:p[0])
        pair,H=blocks.pop(key)
        changes=(weights*(np.sqrt(np.diag(cov))-np.sqrt(np.diag(V))))
        best=np.argmax(changes)
        selections.append(dict(commands=pair,benefit=score,before=objective(cov),after=objective(V),property='.'.join(D.KEYS[best]),largest=float(changes[best])))
        cov=V
    return selections
def fixed(frames):
    q=np.zeros(36);q[3:24:4]=.0025/.002
    origin=deepcopy(frames)
    pupil=D.pupil([],np.zeros(13))
    for r in origin[:72]:
        c=r['control']
        if c['i']==0:continue
        fake=mock([c],q,pupil)[0]
        if c['br']:r['det']=dict(x=fake[6],y=fake[7])
        else:r.update(x=fake[6],y=fake[7],r=fake[8],pixels=1)
    return build(origin,q,np.zeros(13))
def recalc(frames,doc,extra,seed):
    q,s=params(doc)
    pupil=D.pupil(frames,s); rows=D.layout(frames)[1]
    accepted=[]
    for row in extra:
        if not row['pixels'] or row['intensity']<.985*row['meta']['electrons']:continue
        accepted.append(D.encode(row))
    if not accepted:
        return deepcopy(doc)|{'acquisitions':len(frames)+len(extra)},dict(accepted=0)
    joint=np.vstack([rows,*accepted])
    x,V,rms,n=D.stage(q,joint,pupil,True,8,True)
    est=deepcopy(doc['estimates']);est.update(D.estimates(x,V))
    return official(est,len(frames)+len(extra),seed),dict(accepted=len(accepted),rms=float(rms),n=int(n))
