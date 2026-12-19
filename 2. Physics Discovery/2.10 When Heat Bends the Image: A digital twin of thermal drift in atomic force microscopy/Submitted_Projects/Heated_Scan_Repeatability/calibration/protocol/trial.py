"""One-session, chronological stage-displacement check. No mechanistic attribution."""
import sys,io,json,hashlib,csv,zlib,os
from pathlib import Path as P
sys.path.insert(0,str(P(__file__).resolve().parent))
import guard as g,traceio14 as io14,numpy as np
PRIMARY='median3'; PREFIX='prefix_setup'
NO=[PRIMARY,'no_change','last','secant','median_velocity','smooth','trend5']
EARLY=[PREFIX,'prefix_first','prefix_recent','prefix_last5','prefix_running','prefix_affine','prefix_linear']
ALL=NO+EARLY
def at(x,level):
    if x.ndim!=2 or x.shape[1]!=6 or not np.isfinite(x).all():return None
    y=x[:,2]*1.e9;r=x[:,3]-level;b=abs(r)<2000.
    if b.sum()<45 or r[b].min()>-1000 or r[b].max()<1000:return None
    u=r[b];v=y[b];slope=((u-u.mean())@(v-v.mean()))/((u-u.mean())@(u-u.mean()))
    if not -.004<=slope<=-.001:return None
    return float(v.mean()-slope*u.mean()),float(slope),int(b.sum())
def past(history):
    z=np.array([v[1]if v[1] is not None else np.nan for v in history]);q=z[np.isfinite(z)]
    last=float(q[-1]) if len(q)else 0.
    smooth=q[0] if len(q)else 0.
    for v in q[1:]:smooth=(v+smooth)*.5
    pred=dict(median3=np.median(z[-3:]),no_change=0.,last=last,secant=2*z[-1]-z[-2],median_velocity=z[-1]+np.median(np.diff(z[-4:])),smooth=smooth,trend5=z[-5:]@np.array([-.4,-.1,.2,.5,.8]))
    # OLS next index weights 1/5 + 3*(i-2)/10.
    return {n:(float(v) if np.isfinite(v) else last,not np.isfinite(v))for n,v in pred.items()}
def ahead(history,hi,m,prior):
    if hi is None:return {k:(prior['last'][0],True)for k in EARLY}
    good=np.array([(a,b)for a,b,_ in history if a is not None and b is not None])
    setup=good[:10];differences=good[:,1]-good[:,0]
    xc=setup[:,0]-setup[:,0].mean();slope=xc@setup[:,1]/(xc@xc)
    forecast=dict(prefix_setup=hi+np.median(differences[:10]),prefix_first=hi+differences[0],
        prefix_recent=hi+differences[-1],prefix_last5=hi+np.median(differences[-5:]),
        prefix_running=hi+np.median(differences),prefix_affine=setup[:,1].mean()+(hi-setup[:,0].mean())*slope,
        prefix_linear=hi+m*(3600.-12000.))
    return {n:(float(v),False)for n,v in forecast.items()}
def finite_encode(t):
    return json.dumps(t,allow_nan=False,sort_keys=True,default=lambda v:v.item())
def digest(t):return hashlib.sha256(finite_encode(t).encode()).hexdigest()
def array(lines,start,stop):
    v=np.loadtxt(io.BytesIO(b'\n'.join(lines[start:stop])))
    if v.shape!=(stop-start,6):raise ValueError('column layout')
    return v
def run():
    g.start('trial')
    S='a3fb284840dd6b6da157fb624f099d68046f8b561ef8dc4a0d839e6b81b0fb7a'
    root=P('../measured/metrology')
    meta=json.loads((root/'test.json').read_text())
    assert meta['range']==[280852,1402679]and meta['license'].lower()=='cc-by-4.0'
    chain=[];out=g.OUT;dec=[];history=[];targets=[];base=None
    paths=[out/k for k in ('sealed-prefixes.jsonl','targets.csv','table.csv','paired.csv','summary.json')]
    with paths[0].open('x')as stream:
        for phase,ref in [('setup',S),('test',meta['sha256'])]:
            for i,name,h,b in io14.curves(phase,ref):
                assert i==len(history)+1
                if phase=='test':
                    before=past(history)
                    # Commit every forecast that cannot see the current curve.
                    print(finite_encode(dict(i=i,stage='before',past_digest=digest(history),forecasts=before)),file=stream,flush=True)
                lines=b.splitlines();assert len(lines)==1101
                a=array(lines,0,450)
                high=at(a,12000.)
                hi=high[0]-base if high is not None and base is not None else None
                if phase=='test':
                    prefix=ahead(history,hi,high[1]if high else None,before)
                    print(finite_encode(dict(i=i,stage='early',points=len(a),prefix_digest=io14.sha(b'\n'.join(lines[:450])),forecasts=prefix)),file=stream,flush=True)
                    dec.append({**before,**prefix})
                # Reserved suffix is decoded only after both commits.
                z=array(lines,450,1101);center=at(z,3600.);tail=at(z,-4800.)
                xyz=np.concatenate([a,z])
                step=(xyz[-1,2]-xyz[0,2])*1e9/1100
                if not .09<step<.11:raise ValueError('stage scale')
                if i==1:base=center[0]
                def value(w):return w[0]-base if w else None
                history.append((value(high),value(center),value(tail)))
                if phase=='setup':assert high and center and tail
                targets.append(dict(i=i,split=phase,high_nm=value(high),central_nm=value(center),low_nm=value(tail),
                    n_high=high[2] if high else 0,n_central=center[2] if center else 0,n_low=tail[2] if tail else 0,mean_step_nm=step,sha256=h))
                print(finite_encode(dict(i=i,stage='grade',target_digest=digest(targets[-1]))),file=stream,flush=True)
                chain.append(h)
    assert len(history)==50 and len(dec)==40 and len(set(chain))==50
    g.table(paths[1],targets)
    table=[];paired=[]
    ok=np.array([r[1]is not None for r in history[10:]])
    y=np.array([r[1]if r[1] is not None else np.nan for r in history[10:]]);last=np.array([q['last'][0]for q in dec])
    pred=np.array([[e[k][0]for k in ALL]for e in dec]);ab=np.abs(pred-y[:,None])
    setup=np.asarray(history[:10],float)
    side=np.asarray([r[2]-r[0]-np.median(setup[:,2]-setup[:,0])if r[0]is not None and r[2]is not None else np.nan for r in history[10:]])
    for j,k in enumerate(ALL):
        err=pred[:,j]-y;ae=abs(err);use=ok&(abs(y-last)>.2)
        var=pred[:,j]-last
        table.append(dict(method=k,current_points=450 if k in EARLY else 0,available=int(ok.sum()),fallbacks=sum(int(e[k][1])for e in dec),
            MAE_nm=float(np.nanmean(ae)),median_nm=float(np.nanmedian(ae)),bias_nm=float(np.nanmean(err)),rms_nm=float(np.sqrt(np.nanmean(err**2))),
            p90_nm=float(np.nanquantile(ae,.9)),max_nm=float(np.nanmax(ae)),within_half_nm=int((ae<=.5).sum()),
            first20_nm=float(np.nanmean(ae[:20])),last20_nm=float(np.nanmean(ae[20:])),changes=int(use.sum()),
            opposite=int((use&(var*(y-last)<0)).sum()),no_direction=int((use&(var==0)).sum())))
        for i in range(40):
            paired.append(dict(file=i+11,method=k,forecast_nm=pred[i,j],target_nm=y[i],loss_nm=ae[i],fallback=int(dec[i][k][1]),valid=int(ok[i]),last_nm=last[i]))
    g.table(paths[2],table);g.table(paths[3],paired)
    tests=[]
    rng=np.random.default_rng(140635377831)
    idx=(rng.integers(40,size=(10000,8,1))+np.arange(5)[None,None])%40
    means=np.nanmean(ab[idx],axis=(1,2));truth=np.nanmean(ab,axis=0)
    for a,rivals,margin in [(PRIMARY,NO,.10),(PREFIX,NO,.25),(PREFIX,EARLY,.10)]:
        j=ALL.index(a);ix=[ALL.index(b)for b in rivals if b!=a]
        b=min(ix,key=lambda a:truth[a]);delta=ab[:,b]-ab[:,j];values=means[:,ix].min(1)-means[:,j]
        gates=(bool((ok.all()and table[j]['fallbacks']<=min(table[y]['fallbacks']for y in ix))),bool(truth[j]<(1-margin)*truth[b]))
        extra=table[j]['p90_nm']<=table[ALL.index('last')]['p90_nm']if a==PRIMARY else (table[j]['within_half_nm']>=table[b]['within_half_nm']if rivals==NO else True)
        tests.append(dict(method=a,against='before'if rivals==NO else 'matched_prefix',strongest=ALL[b],wins=int((delta>0).sum()),losses=int((delta<0).sum()),ties=int((delta==0).sum()),
            average_advantage_nm=float(np.nanmean(delta)),relative_advantage=1.-float(truth[j]/truth[b]),block_interval_nm=np.quantile(values,[.025,.975]).tolist(),passes=bool(all(gates)and extra)))
    g.save(paths[4],dict(exploratory=True,independent_sessions=1,valid_n=int(ok.sum()),data=meta,comparison=tests,secondary_low_level_MAE_nm=float(np.nanmean(abs(side)))))
    g.seal(out/'trial.sha256',paths);g.live()
if __name__=='__main__':
 if sys.argv[1:]==['--check']:
    g.gate()
    hist=[(k+.01*k*k,k+.25,k-1.) for k in range(10)]
    assert abs(past(hist)['trend5'][0]-10.25)<1e-9
    assert set(ahead(hist,2.,-.002,past(hist)))==set(EARLY)
    print('OK preflight, no files decoded')
 else:run()
