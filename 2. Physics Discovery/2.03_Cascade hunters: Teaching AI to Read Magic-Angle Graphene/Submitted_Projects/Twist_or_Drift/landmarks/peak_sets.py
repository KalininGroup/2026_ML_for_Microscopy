"""One-to-one, sign-constrained matching of sets of interior side peaks."""
from interior import (np,F,load_panel,nominal_nu,PANELS,Library,load_qmc,load_run_npz,Path,
                     argparse,itertools,json,find_peaks,gaussian_filter1d,clean)
from functools import lru_cache


@lru_cache(maxsize=60000)
def match(o,t,tol):
    # For equal cost ties return the cardinality first and energy error second.
    if not o or not t:return (0,0.)
    best=min(match(o[:-1],t,tol),match(o,t[:-1],tol),key=lambda p:(-p[0],p[1]))
    err=abs(o[-1]-t[-1])
    if o[-1]*t[-1]>0 and err<=tol+1.e-6:
        m,e=match(o[:-1],t[:-1],tol)
        best=min(best,(m+1,e+err),key=lambda p:(-p[0],p[1]))
    return best


def maxima(e,M,limit,sig,pr,detrend):
    active=abs(e)<=limit+1.e-6
    es=e[active]
    ix=(es>=es.min()+2.-1.e-6)&(es<=es.max()-2.+1.e-6)&(abs(es)>6.+1.e-6)
    u=F._detrend(M[:,active],es,detrend)
    a=gaussian_filter1d(u,sig/np.median(np.diff(es)),axis=1)
    result=[]
    for y in a:
        if not np.isfinite(y).all():result.append(None);continue
        peaks=find_peaks(y,prominence=pr*np.ptp(y))[0]
        result.append(tuple(float(v) for v in es[peaks[ix[peaks]]]))
    return result


def compare(rows,tol,inward,details):
    def score(p):
        (n_o,n_t,n_m,e,mute_o,mute_t,mute_b)=p
        return dict(tp=int(n_m),fp=int(n_t-n_m),fn=int(n_o-n_m),
                    f1=2*n_m/(n_o+n_t) if n_o+n_t else None,
                    precision=n_m/n_t if n_t else None,recall=n_m/n_o if n_o else None,mae=e/n_m if n_m else None,
                    empty_observed=int(mute_o),empty_theory=int(mute_t),both_empty=int(mute_b))
    counts=np.zeros((2,2,7));n=[0,0]
    records=[]
    for g,orig,ip,qm in rows:
        choose=lambda peaks:tuple(v for v in peaks if not inward or v*g<0)
        data,ipt,qmc=map(choose,(orig,ip,qm))
        h=int(g>=0.)
        n[h]+=1
        for j,theory in enumerate((ipt,qmc)):
            tp,err=match(data,theory,tol)
            counts[h,j,:]+=[len(data),len(theory),tp,err,int(not data),int(not theory),int(not data and not theory)]
        if details:records.append(dict(nu=g,observed=data,ipt=ipt,qmc=qmc))
    def summarize(c,n):
        result=dict(ipt=score(c[0]),qmc=score(c[1]),n=n)
        x,y=result['ipt']['f1'],result['qmc']['f1']
        result['gain']=y-x if x is not None and y is not None else None
        return result
    r=summarize(counts.sum(0),sum(n))
    if details:r.update(by_sign={'minus':summarize(counts[0],n[0]),'plus':summarize(counts[1],n[1])},peaks=records)
    else:r.update(negative=summarize(counts[0],n[0])['gain'],positive=summarize(counts[1],n[1])['gain'])
    return r


def process(s,p):
    panel=p['key']
    e=p['bias']
    raw={}
    for dv in (0.,-.5,.5):
        g,arr=F.to_common_grid(nominal_nu(p)-dv/p['dV'],p['didv'].T)
        raw[dv]=arr
    for name,it in zip(('ipt','qmc'),s.items):
        _,M=F.theory_map(it,s.w,p['T_K'],p['V_mod'],E=e,total=True)
        _,raw[name]=F.to_common_grid(it['nu'],M,mode='nearest')
    main={};test=[]
    for limit,detrend,sigma,prom in itertools.product((60.,35.),(-1,1),(1.5,1.,2.),(.05,.025,.1)):
        sets={k:maxima(e,m,limit,sigma,prom,detrend) for k,m in raw.items()}
        for dv in [0.,-.5,.5]:
            rows=[(nu,obs,ip,qm) for nu,obs,ip,qm in zip(g,sets[dv],sets['ipt'],sets['qmc'])
                  if 1.-1.e-9<=abs(nu)<=3.9+1.e-9 and None not in (obs,ip,qm)]
            for tol,inward in itertools.product((2.,4.,8.),(False,True)):
                detail=limit==60. and detrend==-1 and sigma==1.5 and prom==.05 and dv==0. and tol==4.
                r=compare(rows,tol,inward,detail)
                if detail:
                    main['inward' if inward else 'both']=r
                    print(panel,'inward',inward,'bins',r['n'],[(v,r[v]['tp'],r[v]['fp'],r[v]['fn'],round(r[v]['f1'],4))
                                                             for v in ('ipt','qmc')],flush=True)
                def gain(k):return r['by_sign'][k]['gain'] if detail else r['negative' if k=='minus' else 'positive']
                test.append(dict(limit=limit,detrend=detrend,sigma=sigma,prominence=prom,dv=dv,tol=tol,inward=inward,
                                 n=r['n'],gain=r['gain'],minus=gain('minus'),plus=gain('plus'),
                                 qmc_f1=r['qmc']['f1'],ipt_f1=r['ipt']['f1']))
    assert len(test)==648
    sub={}
    for mode in ('inward','both'):
        v=[row for row in test if row['inward']==(mode=='inward')]
        sub[mode]={}
        for key in ('gain','minus','plus'):
            a=np.array([row[key] for row in v if row[key] is not None])
            sub[mode][key]=dict(n=len(a),win=int((a>1.e-9).sum()),loss=int((a< -1.e-9).sum()),quantiles=np.quantile(a,[0,.5,1]))
        print(panel,mode,sub[mode]['gain'],flush=True)
    return dict(primary=main,sensitivity=sub,all_variants=test)


def run(a):
    assert match((-15.,), (15.,),40.)==(0,0.)
    assert match((8.,12.),(7.,10.,11.),4.)==(2,2.)
    assert match((-24.,-16.),(-21.,-20.),4.)==(2,7.)
    assert match((7.,9.),(9.,),4.)==(1,0.)
    s=Library(names=[],wcrop=110.)
    nu,w,f,c=load_run_npz(a.ipt)
    s.add('ipt',nu,w,f,c,'ipt')
    nu,w,A=load_qmc()
    s.add('qmc',nu,w,A,np.zeros_like(A),'qmc',mirrored=True)
    out={}
    for ds,pn in PANELS:
        if pn in ('fig1c_low_res','fig1c'):
            out[ds]=process(s,load_panel(ds,pn))
    assert len(out)==2
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/'sets.json').write_text(json.dumps(clean(out),allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('ipt','out'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
