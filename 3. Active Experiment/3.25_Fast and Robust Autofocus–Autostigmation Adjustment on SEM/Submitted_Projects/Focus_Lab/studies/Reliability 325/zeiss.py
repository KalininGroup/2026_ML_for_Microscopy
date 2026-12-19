"""Reused DeepFocus settings. Development check for local 3-point estimation only."""
from paths325 import *
import zipfile,io,cv2,pandas as pd
sys.path.insert(0,os.environ['KG_UP'])
from signals import one
def run():
    cv2.setNumThreads(1)
    src=Path(os.environ['EX_DATA'])/'deepfocus_dataset_2.zip'
    with src.open('rb') as f:assert hashlib.file_digest(f,'md5').hexdigest()=='1bf7b423580a1474239ab76a7d50e969'
    out=[]
    with zipfile.ZipFile(src)as z:
        for path in sorted(k for k in z.namelist()if k.endswith('_summary.csv')):
            folder=path.rsplit('/',1)[0];series='/'.join(folder.split('/')[-2:])
            entries={q['fname']:q for q in csv.DictReader(io.TextIOWrapper(z.open(path),encoding='utf-8-sig'))}
            for k,q in entries.items():
                if not k.endswith('_base.png'):continue
                delta=1e6*(float(q['target_wd'])-float(q['wd']))
                off=(round(delta,5),*(round(float(q['target_astig'+axis])-float(q['astigm'+axis]),5)for axis in 'xy'))
                if abs(delta)<1e-9:continue
                vals=[]
                for side in (-1,0,1):
                    name=k.replace('_base.png',f'_pert{side*5000}.png')if side else k
                    b=entries[name]
                    assert abs(1e6*(float(b['wd'])-float(q['wd']))-5*side)<1e-5
                    for a in ('astigmx','astigmy','target_astigx','target_astigy','target_wd'):assert abs(float(q[a])-float(b[a]))<1e-8
                    im=cv2.imdecode(np.frombuffer(z.read(folder+'/'+name),np.uint8),-1)
                    assert im.shape==(1536,2048)
                    vals.append(one(im)[17])
                l,c,r=vals;den=2*c-l-r
                direction=np.sign(r-l)
                quad=float(np.clip(2.5*(r-l)/den,-5,5)) if den>1e-8 else 5*direction
                out.append(dict(series=series,offset=str(off),delta=delta,inside=int(abs(delta)<5),l=l,c=c,r=r,estimate=quad,stay=abs(delta),pair=abs(delta-2.5*direction),quad=abs(delta-quad),best3=abs(delta-[-5,0,5][np.argmax(vals)])))
    df=pd.DataFrame(out);assert len(df)==130 and df.offset.nunique()==90
    df.to_csv(R/'zeiss.csv',index=False)
    s=df.groupby(['inside','offset'])[['stay','pair','quad','best3']].mean()
    print(s.groupby(level=0).agg(['mean','size']))
    s.to_csv(R/'zeiss_offsets.csv')
if __name__=='__main__':run()

