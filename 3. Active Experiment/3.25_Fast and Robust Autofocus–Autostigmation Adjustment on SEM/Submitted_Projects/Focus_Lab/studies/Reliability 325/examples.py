from reliability import *
import base64,cv2
sys.path.insert(0,os.environ['KG_UP'])
from sem_fastgym.oob_synth import GridImages,GridSynth,load_bundled_fit
from signals import one
def example(n,how):
    v=f'vol_{n:02d}';df=table(v)
    b=df[(df.split=='date')&(df.seed==325)&(df.arm=='agreement')&(df.cap==25)&(df.exit==0)].copy()
    ss=pd.read_csv(R/'results'/f'{v}_stops.csv.gz')
    ss=ss[(ss.method=='ratio')&(ss.split=='date')&(ss.seed==325)&(ss.cap==25)]
    certificate={(r.z,r.x,r.y):r.requests for r in ss.itertuples()}
    if how=='fast':
        early=pd.read_csv(R/'results'/f'{v}_stops.csv.gz').query("method=='early' and split=='date' and seed==325")
        certificate={(r.z,r.x,r.y):r.requests for r in early.itertuples()}
    risk=pd.read_csv(R/'results'/f'{v}_risk.csv.gz')
    peaks={(r.z,r.x,r.y) for r in risk.itertuples()if r.split=='date'and r.seed==325 and r.peak}
    def qualifies(r):
        start=(r.z,r.x,r.y)
        if how=='ratio':return start in certificate and r.synthetic and not r.exact
        if how=='fast':return r.strict and certificate.get(start,100)<r.requests
        if how=='peak':return start in peaks and (not r.synthetic or v=='vol_24')
        if how=='depart':return not r.exact and r.first and not r.synthetic
        if how=='success':return r.strict and r.requests<=21 and min(map(abs,start))>=1
        return r.strict and r.requests>=22
    candidates=[r for r in b.itertuples()if qualifies(r)]
    if not candidates:return None
    r=candidates[len(candidates)//2]
    gi=GridImages(Path(os.environ['SEM_DATA']),v,cache_size=30);h=gi.half[0]
    syn=GridSynth(gi,load_bundled_fit(v,expected_n_images=len(gi.offsets())-1))
    a=read(v);ix=arr(v,'index')
    i,start,nrows,_=ix[ix[:,0]==r.Index][0]
    folder=next(d for d in (R/'pred').glob('date_*')if (d/f'{v}.npz').exists())
    with np.load(folder/f'{v}.npz')as handle:score=handle['learned'][start:start+nrows]
    pose=(r.z,r.x,r.y);out=[]
    for j,d in enumerate([(0,0,0)]+decode(r.path)):
        pose=tuple(x+y for x,y in zip(pose,d));ext=max(map(abs,pose))>h
        im=syn.frame(pose)[0] if ext else gi.image(pose)
        ft=one(im);expected=a[tuple(q+h+2 for q in pose)]
        np.testing.assert_allclose(ft,expected,rtol=1.e-5,atol=2.e-5)
        ok,png=cv2.imencode('.png',im)
        assert ok
        out.append(dict(p=pose,d=d,ext=ext,weak=round(float(ft[17]),5),total=round(float(ft[0]),5),score=round(float(score[j-7]),4)if j>=7 else None,image=base64.b64encode(png).decode()))
    assert int(not any(pose))==r.exact
    return dict(v=v,date=r.date,how=how,frames=out,exact=r.exact,strict=r.strict,cert=certificate.get((r.z,r.x,r.y)),travel=r.travel)
if __name__=='__main__':
    cv2.setNumThreads(1)
    records=[]
    for v,mode in [(1,'success'),(14,'ratio'),(14,'peak'),(24,'peak'),(35,'depart'),(35,'long'),(16,'peak'),(21,'peak'),(15,'fast')]:
        case=example(v,mode)
        if case:
            records.append(case)
            print(v,mode,len(case['frames']),case['cert'],case['frames'][-1]['p'])
    (R/'examples.json').write_text(json.dumps(records,separators=(',',':')))

