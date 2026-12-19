"""External acquisition with frozen source-only scales. No training on S2."""
from pathlib import Path
import numpy as np,sys,json,struct,hashlib,os,csv
from scipy import ndimage as ndi
w=Path(__file__).parent.resolve()
repo=Path(os.environ['ASROOT'])
sys.path[:0]=[str(w),str(repo/'uncertainty')]
import fit as nf
import external as old
import registration as reg
from features import displacement,norm
src=w/'mdf'
o=w/'zhang'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def frames():
    m=src/'S2.emi';f=src/'S2_2.ser'
    assert sha(m)=='714e8f25f94bd0081b96204980e2ddf7631754332365d8a38a134752cfe6f46f'
    assert sha(f)=='31956aed9ca5ba5b477d098d3a0000937c5528d16fe3c4c9d403a3cb1d6b36e3'
    meta=m.read_bytes()
    assert meta.index(b'Preview BF_DF')<meta.index(b'S2_1.ser')<meta.index(b'Preview HAADF')<meta.index(b'S2_2.ser')
    buf=f.read_bytes()
    h=struct.unpack_from('<HHHIIIIII',buf)
    assert h[:7]==(18761,407,528,16674,16722,500,500)
    offsets=struct.unpack_from('<500I',buf,h[7]);assert len(set(offsets))==500
    y,x=np.mgrid[:352,:352]
    for pos in offsets:
        a,dx,c,d,dy,l,kind,nx,ny=struct.unpack_from('<ddIddIHII',buf,pos)
        assert kind==2 and nx==ny==256 and abs(dx*1.e12-21.763757545821197)<1.e-7 and dy==dx
        img=np.frombuffer(buf,dtype='<u2',offset=pos+50,count=nx*ny).reshape(ny,nx)
        pix=dx*1.e12
        z=ndi.map_coordinates(img.astype(float),[(y-175.5)*15.625/pix+127.5,(x-175.5)*15.625/pix+127.5],order=3,mode='reflect')
        assert np.isfinite(z).all() and np.ptp(z)>0
        yield z
def scale():
    prev=np.load(w/'noise/estimates.npz')['pred'].reshape(-1,9)
    rows=sorted(nf.rows(nf.obs/'paired.csv'),key=lambda r:(int(r['image']),int(r['cell'])))
    err=np.asarray([float(r['A'])for r in rows])
    assert np.allclose(prev[:,8],[float(r['bound'])for r in rows])
    q=lambda x:float(np.quantile(x,.9,method='higher'))
    return {'flat':q(err),'moment':float(np.sqrt(np.mean(err**2)*np.log(10))),'learned_scale':q(err/prev[:,8]),'proxy_scale':q(err/prev[:,2]),'offset':q(err-norm(prev[:,:2]))}
def predict():
    o.mkdir(exist_ok=False)
    par=scale()
    old.save(o/'scales.json',par)
    stack=np.stack(list(frames()))
    np.save(o/'resampled.npy',stack,allow_pickle=False)
    old.TEST=np.arange(0,500,5)
    old.modes=['full']
    old.predict_external(stack,o/'sealed',w/'inputs')
    seal=old.get(o/'sealed/sealed.json')
    supplement={}
    for i in old.TEST:
        key=f'unet-{i}'
        if not seal['log'][key]['available']:continue
        z=old.unpack(o/'sealed'/(key+'.npz'))
        idx=z['filtered'][z['ix']]
        assert (idx>=0).all()
        _,var,ok=nf.fit(stack[i],z['v'][:,:2])
        sd=np.sqrt(var[idx[:,0]]+var[idx[:,1:]].sum(1)/16)*15.625
        good=ok[idx].all(1)
        fallback=float(np.median(sd[good])) if good.any()else par['flat']/np.sqrt(2*np.log(10))/par['proxy_scale']
        amplitude=norm(displacement(z['v'][idx,:2]))*15.625
        supplement[key]=np.column_stack([amplitude,np.where(good,sd,fallback)*np.sqrt(2*np.log(10)),good])
    np.savez_compressed(o/'sealed/proxy.npz',**supplement)
    old.save(o/'before-scoring.json',{p.name:sha(p) for p in (o/'scales.json',o/'sealed/sealed.json',o/'sealed/proxy.npz')})
def score():
    stack=np.load(o/'resampled.npy')
    par=old.get(o/'scales.json');seal=old.get(o/'sealed/sealed.json')
    assert old.get(o/'before-scoring.json')=={p.name:sha(p) for p in (o/'scales.json',o/'sealed/sealed.json',o/'sealed/proxy.npz')}
    assert seal['stack_hash']==hashlib.sha256(stack.tobytes()).hexdigest() and par==scale()
    for key,r in seal['log'].items():
        if r['available']:assert r['hash']==sha(o/'sealed'/(key+'.npz'))
    proxy=old.unpack(o/'sealed/proxy.npz')
    scores=[];blocks=[];ret=[];detail=[]
    for j in range(20):
        z=stack[j*25:(j+1)*25]
        t,steps,lo,hi,im1,im2=reg.register(z)
        hi=np.floor(351+t.min(0)-32)
        pa,pb=reg.peaks(im1),reg.peaks(im2)
        ia,ib,n=reg.units(pa,pb,lo,hi)
        p90=amp=None
        if len(ia):
            v=displacement(pa[ia,:2])*15.625
            p90=float(np.quantile(norm(v-displacement(pb[ib,:2])*15.625),.9));amp=float(np.quantile(norm(v),.90))
        width=float(min(hi-lo+1));maxstep=max(a['size']for a in steps)
        gate=bool(len(ia)>=150 and p90<=5 and width>=224 and maxstep<=8)
        blocks.append(dict(block=j,eligible_A=n,units=len(ia),width=width,maxstep=maxstep,p90=p90,amplitude90=amp,gate=gate))
        print(j,len(ia),p90,gate,flush=True)
        for label,pts,ix in [('A',pa,ia),('B',pb,ib)]:
            for tag in ['unet','starter']:
                nlink=ntotal=nraw=nsm=0;values=[]
                for b in reg.TEST:
                    i=25*j+int(b);key=f'{tag}-{i}'
                    ntotal+=len(ix)
                    if not len(ix) or not seal['log'][key]['available']:continue
                    record=old.unpack(o/'sealed'/(key+'.npz'))
                    old.modes=['full']
                    r,_,c=old.score_frame(record,pts,ix,t[b],i,tag)
                    nraw+=c['raw_usable'];nsm+=c['smooth_usable'];nlink+=c['linked']
                    for z in r:
                        item=dict(block=j,target=label,tag=tag,frame=i,cell=z['cell'],center=z['center'],exact=z['exact'],smooth=z['smooth_err'],raw=z['raw_err'],raw_ok=z['raw_ok'],learned=z['upper'])
                        if tag=='unet':
                            index=np.where(record['ix']==z['center'])[0].item()
                            length,scale0,good=proxy[key][index]
                            item.update(magnitude=length,proxy=scale0,valid=int(good))
                        values.append(item)
                detail.extend(values)
                ret.append(dict(block=j,target=label,tag=tag,n=ntotal,linked=nlink,exact=sum(z['exact'] for z in values),raw_usable=nraw,smooth_usable=nsm))
                if tag!='unet' or not len(values):continue
                col=lambda k:np.array([v[k]for v in values])
                y=col('smooth')
                for model,radius in dict(learned=col('learned'),learned_adj=col('learned')*par['learned_scale'],flat=np.full(len(y),par['flat']),moment=np.full(len(y),par['moment']),amplitude_plus=col('magnitude')+par['offset'],jacobian_adj=col('proxy')*par['proxy_scale']).items():
                    scores.append(dict(block=j,target=label,arm=model,n=len(y),radius=radius.mean(),loss=np.maximum(.9*(y-radius),.1*(radius-y)).mean(),hits=int(sum(y<=radius)),coverage=(y<=radius).mean(),missing_as_miss=sum(y<=radius)/ntotal))
    nf.write(o/'blocks.csv',blocks);nf.write(o/'retention.csv',ret)
    if scores:nf.write(o/'scores.csv',scores)
    if detail:
        for x in detail:
            for k in ('magnitude','proxy','valid'):x.setdefault(k,'')
        nf.write(o/'cases.csv',detail)
    for t in ['A','B']:
        for k in sorted(set(x['arm']for x in scores)):
            print(t,k,np.mean([[r[n]for n in ('loss','radius','coverage','missing_as_miss')]for r in scores if r['target']==t and r['arm']==k],0).round(4))
if __name__=='__main__':
    if sys.argv[1]=='predict':predict()
    elif sys.argv[1]=='score':score()
    else:raise ValueError()
