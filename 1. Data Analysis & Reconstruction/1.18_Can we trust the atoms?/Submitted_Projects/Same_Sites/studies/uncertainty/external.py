"""Two separate steps. Save predictions for all linked centres before reference fitting."""
from pathlib import Path
import sys,os,hashlib
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from archive import here,repo,save,write_table,digest,measurements,unpack,get
from evaluate import sample,assess
from predict import transfer,matrix
from features import describe,displacement,norm
from registration import TEST,register,peaks,units
import numpy as np
os.environ['CELL_ROOT']=str(repo)
sys.path.insert(0,str(repo/'cells'))
import propose,matching,detector,starter_fast
from verify import check

def readouts(im,net,device):
    out={}
    for i,sigma in enumerate((0.,1.)):
        h=detector.maps(net,device,[im],sigma)[0]
        for tag,d in [('unet',detector.locate(h)),('starter',starter_fast.predict(im,sigma,4,.25))]:
            out[tag+str(i)]=np.column_stack([d['xy'],d['confidence']])
    return out

modes=['amplitude','centroid','constant','scale','motion','confidence','readout','unsigned','shuffle','randomized','full','quantile']
def estimate(tag,test,fields):
    rows,F,_=measurements(tag)
    y,ok,g,trnames,_,_=sample(rows)
    return {m:transfer(m,matrix(F,m,trnames),y,g,matrix(test,m,fields)) for m in modes}

def predict_external(stack,out,weights):
    out.mkdir(exist_ok=False,parents=True)
    net,device=detector.detector(weights)
    scans={int(i):readouts(stack[i],net,device) for i in TEST}
    logs={}
    for tag in ['unet','starter']:
        inputs=[];fields=[];index={}
        for i in TEST:
            u=scans[i][tag+'0'];v=scans[i][tag+'1']
            if min(len(u),len(v))<7:
                logs[f'{tag}-{i}']=dict(available=False,raw=len(u),smooth=len(v))
                continue
            p=propose.compute(u,v)
            ix,d,pixels,joint=describe(stack[i],u,v,p,15.625)
            if not len(ix):
                logs[f'{tag}-{i}']=dict(available=False,raw=len(u),smooth=len(v))
                continue
            inputs.append({**d,**pixels,**joint})
            fields.extend([int(i)]*len(ix))
            index[i]=dict(u=u,v=v,ix=ix,raw=p['raw'],filtered=p['filtered'],complete=p['complete'])
        if not inputs:continue
        fields=np.array(fields)
        test={k:np.concatenate([x[k] for x in inputs]) for k in inputs[0]}
        estimates=estimate(tag,test,fields)
        for i,z in index.items():
            f=out/f'{tag}-{i}.npz'
            np.savez_compressed(f,**z,**{m:estimates[m][fields==i] for m in modes})
            logs[f'{tag}-{i}']=dict(available=True,raw=len(z['u']),smooth=len(z['v']),proposals=len(z['ix']),hash=digest(f))
    save(out/'sealed.json',dict(stack_hash=hashlib.sha256(stack.tobytes()).hexdigest(),device=str(device),log=logs))
    print('Sealed predicted errors before fitting references',len(logs),device,flush=True)

def assigned(x,p,shift):
    matches,dist=matching.match(x[:,:2]+shift,p[:,:2],2.,force=True)
    ix=np.full(len(p),-1)
    ix[matches[:,1]]=matches[:,0]
    return ix

def score_frame(z,pts,units,shift,i,tag):
    a=assigned(z['u'],pts,shift);b=assigned(z['v'],pts,shift)
    tx=displacement(pts[units,:2])*15.625
    rows=[];preds={m:[] for m in modes}
    key={x:j for j,x in enumerate(z['ix'])}
    rawpass=0
    for uid,u in enumerate(units):
        center=a[u[0]]
        if center<0:continue
        I=z['raw'][center]
        J=z['filtered'][center]
        rawok=set(I)==set(a[u])
        v=displacement(z['u'][I[None],:2])[0]*15.625
        rawerr=norm(v-tx[uid])
        rawpass+=int(rawok and rawerr<=10.)
        if center not in key:continue
        truth=dict(zip(a[u],b[u]))
        exact=rawok and all(truth[x]==y for x,y in zip(I,J))
        val=displacement(z['v'][J[None],:2])[0]*15.625
        err=norm(val-tx[uid])
        rows.append(dict(image='STO'+str(i),group='STO',center=int(center),cell=uid,exact=int(exact),smooth_err=err,
                         raw_err=rawerr,raw_ok=int(rawok),tag=tag,estimate=z['full'][key[center],0],upper=z['full'][key[center],1]))
        for m in modes:preds[m].append(z[m][key[center]])
    return rows,preds,dict(n=len(units),linked=len(rows),raw_usable=rawpass,
             smooth_usable=sum(r['exact'] and r['smooth_err']<=10 for r in rows),
             raw_assigned=int((a>=0).sum()),smooth_assigned=int((b>=0).sum()))

def score_external(stack,out):
    seal=get(out/'sealed.json')
    assert seal['stack_hash']==hashlib.sha256(stack.tobytes()).hexdigest()
    for k,item in seal['log'].items():
        if item['available']:assert item['hash']==digest(out/(k+'.npz'))
    t,steps,lo,hi,im1,im2=register(stack)
    pa,pb=peaks(im1),peaks(im2)
    ia,ib,count=units(pa,pb,lo,hi)
    delta=norm(displacement(pa[ia,:2])-displacement(pb[ib,:2]))*15.625
    p90=float(np.quantile(delta,.9)) if len(ia) else None
    amplitude=float(np.quantile(norm(displacement(pa[ia,:2]))*15.625,.90)) if len(ia) else None
    tests=dict(steps=bool(max(s['size'] for s in steps)<=8),area=bool(np.min(hi-lo+1)>=384),
               units=len(ia)>=150,reference=p90 is not None and p90<=5.)
    gate=dict(reference_amplitude_p90=amplitude,non_null=amplitude is not None and amplitude>=10.,shifts=steps,common_width=(hi-lo+1).tolist(),a=len(pa),b=len(pb),eligible_A=count,
              eligible_both=len(ia),median_pm=float(np.median(delta)) if len(ia) else None,p90_pm=p90,
              gates=tests,passed=all(tests.values()))
    save(out/'reference.json',gate)
    print(gate['gates'],len(ia),p90,flush=True)
    if not len(ia):return
    np.savez_compressed(out/'reference.npz',pa=pa,pb=pb,ia=ia,ib=ib,shifts=t)
    results={}
    for label,pts,mem in [('A',pa,ia),('B',pb,ib)]:
        for tag in ('unet','starter'):
            rows=[];pr={m:[] for m in modes};counts={}
            for i in TEST:
                k=f'{tag}-{i}'
                if not seal['log'][k]['available']:
                    counts[str(i)]=dict(n=len(mem),linked=0,raw_usable=None,smooth_usable=0)
                    continue
                z=unpack(out/(k+'.npz'))
                rec,est,cnt=score_frame(z,pts,mem,t[i],i,tag)
                counts[str(i)]=cnt
                rows.extend(rec)
                for m in modes:pr[m].extend(est[m])
            result=dict(frames=counts,total=len(rows),methods={},individual={})
            results[label+'_'+tag]=result
            if not rows:continue
            y,ok,g,f,ids,exact=sample(rows)
            for m in modes:
                P=np.stack(pr[m])
                stats,keep=assess(y,ok,P,g,f,ids,exact)
                result['methods'][m]=stats['macro']
                byframe,_=assess(y,ok,P,f,f,ids,exact)
                result['individual'][m]=byframe['groups']
                for j,r in enumerate(rows):
                    r[m+'_pm']=P[j,0];r[m+'_upper']=P[j,1]
            write_table(out/(label+'_'+tag+'.csv'),rows)
    save(out/'summary.json',results)

if __name__=='__main__':
    check()
    action,src,out=sys.argv[1:4]
    stack=np.load(src,allow_pickle=False)
    assert stack.shape==(25,512,512) and np.isfinite(stack).all()
    if action=='predict':predict_external(stack,Path(out),Path(sys.argv[4]))
    elif action=='score':score_external(stack,Path(out))
    else:raise ValueError(action)
