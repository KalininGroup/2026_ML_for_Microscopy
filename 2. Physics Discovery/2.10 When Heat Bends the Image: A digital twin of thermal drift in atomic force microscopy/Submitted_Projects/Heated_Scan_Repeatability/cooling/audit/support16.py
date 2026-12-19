"""Cross-check the signed box crossings without importing the original floor solver."""
import os
for name in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np
from scipy.linalg import eigh
import json,time,csv,io,shutil
from pathlib import Path
from hashlib import sha256
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit16 import sealed

SEAL="46c6dd515b96ab3119fbc53d6671cd2cd7c647f8c7162565c66537ab998bc257"
ROOT=Path(__file__).resolve().parent
def budget():
    if time.process_time()>240:
        raise RuntimeError("Resource limit")
if not __debug__:raise SystemExit("Require assertions")
budget()
book=sealed(SEAL)
assert sha256(book["physics.py"]).hexdigest()=="b66611555451791438435b9296057d39589304064bbcb4d626d7bb6471269b27"
# Use the signed network alone for its structural constants. The generalized
# eigensolver, integration-by-parts and support calculations are independent.
import types,sys
mod=types.ModuleType("verified_physics")
sys.modules[mod.__name__]=mod
exec(compile(book["physics.py"],"physics.py","exec"),mod.__dict__)
net=mod.apparatus()
r0,U0,_=mod.modes(net)
r,U=eigh(net.H,np.diag(net.C),driver="gvd")
I=np.eye(40); mean=I[[0,8,27,35]].mean(0)
D=np.stack([mean,mean-I[38],I[36]-I[37],I[0]-I[35],I[38]-I[39],I[39]-mean],1)
A=np.array([[3.1,-1.5,.55],[2.6,3.,-.40],[15.,-8.,1.2],[1.2,2.,.2],[.9,-.6,.20],[.4,-.8,.20]])
assert np.max(abs(net.P-D@A))<1e-13
t0=96.+1.05/256
W=U.T@D; W0=U0.T@D
E=.05*abs(A)
report=dict(seal=SEAL,source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
for tag in ("test","shift"):
    inputs=book["study/"+tag+"-inputs.jsonl"].splitlines()
    review=list(csv.DictReader(io.StringIO(book["study/"+tag+"-audit.csv"].decode())))
    waits=list(csv.DictReader(io.StringIO(book["study/"+tag+"-waits.csv"].decode())))
    assert len(inputs)==len(review)==len(waits)==(4096 if tag=="test" else 512)
    m=dict(n=len(inputs),observed_floor_matches=0,certified_by_prefix=0,certified_by_sign=0,preceding_witnesses=0,
        smallest_accepted_margin_nm=1.,smallest_preceding_margin_nm=1.,smallest_signed_margin_nm=1.,
        max_terminal_state_difference_K=0.,max_support_perturbation_nm=0.,
        max_z_perturbation_nm=0.,min_margin_over_global_representation_error=None)
    uncertified=[]
    for idx,(line,a,w) in enumerate(zip(inputs,review,waits)):
        if idx%64==0:budget()
        q=json.loads(line)
        assert q["i"]==int(a["i"])==int(w["i"])
        wait=int(w["mechanics_floor"]); assert wait==int(a["box"]) and wait>0
        m["observed_floor_matches"]+=int(int(w["observer"])==wait)
        p=np.array(q["profile"]); gamma=q["rate"]; f=net.S*np.r_[q["source"],np.ones(4)]
        rates=gamma*r; ref=gamma*r0
        dt=np.diff(p[:,0]); dy=np.diff(p[:,1])
        ages=p[-1,0]-p[1:,0]
        # Integration by parts, since the first and last command levels are zero.
        z=gamma*(U.T@f)*((np.exp(-np.outer(rates,ages))*np.expm1(-np.outer(rates,dt)))@(dy/dt))/(rates*rates)
        # Separately reconstruct the exact floating inputs to the original solver.
        x=np.outer(ref,dt);s=-np.expm1(-x)/x;b=(1.-s)/x
        refz=gamma*(U0.T@f)*np.sum(np.exp(-np.outer(ref,ages))*dt*((s-b)*p[:-1,1]+b*p[1:,1]),axis=1)
        m["max_terminal_state_difference_K"]=max(m["max_terminal_state_difference_K"],float(np.max(abs(U@z-U0@refz))))
        early=wait-1+t0
        # Uniform upper bound on coordinate-norm differences between the two
        # modal representations, including the rate discrepancy, for t>=early.
        g=z[:,None]*W; g0=refz[:,None]*W0
        minrate=np.minimum(rates,ref)
        tmax=np.maximum(1/minrate,early)
        perturb=np.exp(-minrate*early)[:,None]*abs(g-g0)
        perturb+=((abs(rates-ref)*tmax*np.exp(-minrate*tmax))[:,None]*abs(g0))
        pert=float(np.linalg.norm(perturb.sum(0)@(abs(A)+E)))
        m["max_support_perturbation_nm"]=max(m["max_support_perturbation_nm"],pert)
        coeff=g*np.exp(-rates[:,None]*(t0+wait))
        ramp=coeff.cumsum(0)
        bound=np.linalg.norm(abs(ramp@A)+abs(ramp)@E,axis=1)
        now=float(bound[-1])
        before=(np.exp(-rates*early)@g)
        support=float(np.linalg.norm(abs(before@A)+abs(before)@E))
        # Exhibit a single admissible coefficient matrix achieving the support.
        corner=A+np.sign(before)[:,None]*np.sign(before@A)[None,:]*E
        assert abs(np.linalg.norm(before@corner)-support)<1e-12
        m["preceding_witnesses"]+=int(support>1.)
        if bound.max()<=1.:
            m["certified_by_prefix"]+=1
        else:
            # Sufficient sign test for every allowed matrix simultaneously.
            v=coeff@A;radius=abs(coeff)@E
            lead=rates[0]*np.sum(np.maximum(abs(v[0])-radius[0],0)**2)
            adverse=-(v@v.T)+abs(v)@radius.T+radius@abs(v).T+radius@radius.T
            cost=np.tril(np.maximum(adverse,0)*(rates[:,None]+rates),-1).sum()
            if lead>cost and now<=1.:m["certified_by_sign"]+=1
            else:uncertified.append(int(a["i"]))
        m["smallest_accepted_margin_nm"]=min(m["smallest_accepted_margin_nm"],1.-now)
        m["smallest_preceding_margin_nm"]=min(m["smallest_preceding_margin_nm"],support-1.)
        m["smallest_signed_margin_nm"]=min(m["smallest_signed_margin_nm"],1-float(a["box_upper"]),float(a["preceding_witness"])-1)
        m["max_z_perturbation_nm"]=max(m["max_z_perturbation_nm"],
            float(np.max(abs(np.exp(-rates*early)@g-np.exp(-ref*early)@g0))))
    m["noncertified"]=uncertified
    m["min_margin_over_global_representation_error"]=m["smallest_signed_margin_nm"]/m["max_support_perturbation_nm"]
    report[tag]=m
budget()
report["cpu_seconds"]=time.process_time()
assert all(report[k]["observed_floor_matches"]==n and not report[k]["noncertified"] for k,n in (("test",4096),("shift",512)))
print(json.dumps(report,indent=2))
