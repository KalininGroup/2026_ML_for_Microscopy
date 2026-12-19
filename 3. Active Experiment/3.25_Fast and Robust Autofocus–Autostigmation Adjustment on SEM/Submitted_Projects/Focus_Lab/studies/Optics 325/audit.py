"""Read the prior synthetic paths, verify their accounting and check a limiting case of Column.psf.
No images generated, controller changes, network or instrument API calls. Standard library only.
"""
import csv,math,os,importlib.util,hashlib
from pathlib import Path
from collections import defaultdict, Counter
from types import SimpleNamespace
D=Path(__file__).resolve().parent
S=D.parent/'Decision 325'
source=Path(os.environ['ED325'])/'payload/sem/sem_twin/column.py'
def audit():
    groups=defaultdict(dict)
    for step in ['1.5','3','4.5']:
        paths=sorted((S/'sim'/step).glob('*.csv'))
        assert len(paths)==8
        for p in paths:
            with p.open(newline='')as f:
                for r in csv.DictReader(f):
                    k=(step,r['field'],r['mag'],r['rule'])
                    start=tuple(int(r[c]) for c in 'zxy')
                    q=list(start)
                    commands=bytes.fromhex(r['path'])
                    assert len(commands)+1==int(r['requests'])<=25
                    for v in commands:
                        m=(v//25-2,v//5%5-2,v%5-2)
                        assert sum(a!=0 for a in m)==1 and max(map(abs,m))<=2
                        q=[a+b for a,b in zip(q,m)]
                    assert sum(map(abs,q))==int(r['error'])
                    assert (not any(q))==(r['outcome']=='success')
                    assert start not in groups[k]
                    groups[k][start]=(tuple(q),len(commands)+1)
    assert len(groups)==96
    with (S/'sim_checks.csv').open()as f:
        for r in csv.DictReader(f):
            g=groups[format(float(r['step']),'g'),r['field'],r['mag'],r['rule']]
            assert len(g)==16 and sum(not any(q)for q,_ in g.values())/16==float(r['exact'])
    rows=[]
    for (step,field,mag,rule),g in groups.items():
        if rule!='agreement':continue
        row=dict(step_um=step,field=field,mag=mag,n=len(g),exact=sum(not any(q)for q,_ in g.values()),
            z_only=sum(q[0]!=0 and q[1:]==(0,0) for q,_ in g.values()),
            stig_only=sum(q[0]==0 and q[1:]!=(0,0) for q,_ in g.values()),
            both=sum(q[0]!=0 and q[1:]!=(0,0)for q,_ in g.values()),timeout_length=sum(n==25 for _,n in g.values()))
        for arm in ['plain','combined','reverse']:
            other=groups[step,field,mag,arm]
            assert g.keys()==other.keys()
            row[arm]=sum(not any(q)for q,_ in other.values())
            row['gain_vs_'+arm]=sum(not any(g[s][0]) and any(other[s][0]) for s in g)
            row['loss_vs_'+arm]=sum(any(g[s][0]) and not any(other[s][0]) for s in g)
        rows.append(row)
    print('Verified',sum(map(len,groups.values())),'archived synthetic traces')
    for mag in ['250000','500000']:
        print(mag,{k:sum(r[k]for r in rows if r['mag']==mag and r['step_um']=='3') for k in list(rows[0])[3:]})
    return rows
def algebra():
    # Test the analytic identity under fixed beam parameters. No live application.
    spec=importlib.util.spec_from_file_location('offline_first_order',source)
    c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
    alpha=.01; A=3e-6
    optical=SimpleNamespace(alpha=lambda *_:alpha,probe_size=lambda *_:2.355e-9,alpha_ref=alpha,
        stig_m=[[1.,0.],[0.,1.]],ap_k=[[0.,0.],[0.,0.]],kq=0.)
    state=SimpleNamespace(aperture=0,wd=.005,volts=5000,current=1e-10,hidden=dict(stig_x=0,stig_y=0,ap_x=0,ap_y=0),stig_x=6.,stig_y=0.,ap_align_x=0,ap_align_y=0)
    def energy(z,f):
        u,v,*_=c.Column.psf(optical,state,z)
        return [math.exp(-(2*math.pi*f*s)**2)for s in (u,v)]
    rows=[]
    for k in (.25,.5,1.):
        f=math.sqrt(k)/(math.pi*alpha*A)
        ref=energy(0,f)
        for t in (.1,.5,1.):
            a=energy(t*A,f);tr=sum(a)/sum(ref);lo=min(a)/min(ref)
            assert math.isclose(tr,math.exp(-k*t*t)*math.cosh(2*k*t),abs_tol=1e-12)
            assert math.isclose(lo,math.exp(-k*(t*t+2*t)),abs_tol=1e-12)
            rows.append(dict(KA2=k,z_over_A=t,trace_ratio=tr,weak_ratio=lo))
    print('Analytical identities agree with Column.psf in all',len(rows),'unit cases. File SHA256',hashlib.sha256(source.read_bytes()).hexdigest())
    print(rows[-2])
    return rows
if __name__=='__main__':
    a,b=audit(),algebra()
    for name,rows in [('recount.csv',a),('identity.csv',b)]:
        with (D/name).open('w',newline='')as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

