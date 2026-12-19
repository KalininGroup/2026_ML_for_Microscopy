"""Generate the scientific source plates for the jury films from the study data.
Run with python -m presentation.documentary in the repository root.
Francisco Angulo de Lafuente / Agnuxo1Lab · MIT. Data credits in NOTICE.txt.
"""
from pathlib import Path
import math, json, hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from .art import HOME, DATA, RES, EXTRA, TYPE, MEDIA, frame, rows, data_json, index, face
from study.model import RESERVOIRS,make_patches,T,pixel_x
from study.analysis import order

OUT=MEDIA/'documentary'
OUT.mkdir(exist_ok=True,parents=True)
DARK='#061219'
MINT='#89eadb'
GOLD='#ffda8b'
INK='#071319'
MAP={}
def record(name,im):
    im.save(OUT/(name+'.png'))
    MAP.setdefault('plates',{})[name]=[im.width,im.height]
def display(a,x,y,w,h,size,soft=True):
    # All measurements and markers refer to the unscaled coordinates, integer pixel centres.
    assert x>=0 and y>=0 and x+w<=a.shape[1] and y+h<=a.shape[0]
    v=np.clip(a[y:y+h,x:x+w],0,1)**.78
    gray=Image.fromarray(np.rint(v*255).astype('uint8'))
    return gray.resize((size,round(size*h/w)),Image.Resampling.BICUBIC if soft else Image.Resampling.NEAREST)
def shot(name,f,x,y,w,h,size):
    record(name, display(f['det']['processed'],x,y,w,h,size))
def marker(f,j):
    k,=f['pairs'][f['pairs'][:,1]==j,0]
    p=f['det']['xy'][int(k)]
    return dict(column=int(k),xy=p.tolist(),error=float(np.linalg.norm(p-f['ref'][j])))
def crystal():
    iid='wei-0009'
    raw=frame(iid)
    gauss=frame(iid,1.)
    nm=float(index('wei')[iid]['pixel_size_nm'])
    assert abs(nm-.01577)<1e-10
    j=342
    gx,gy=raw['ref'][j]
    assert np.array_equal(raw['ref'],gauss['ref'])
    # 224 by 126 raw pixels, registered point held close to the right third.
    x,y,w,h=81,191,224,126
    rect=[x,y,w,h]
    u,v=(gx-x+.5)*1920/w,(gy-y+.5)*1920/w
    shot('crystal',raw,*rect,2304)
    shot('restore',gauss,*rect,2304)
    locs=[marker(f,j) for f in (raw,gauss)]
    assert [round(f['error'],3) for f in locs]==[1.812,.699]
    # Store both views on the same display grid. No interpolation between the two detector outputs.
    sx,sy,b=int(round(gx))-7,int(round(gy))-7,15
    for label,f in [('focus0',raw),('focus1',gauss)]:
        record(label,display(f['det']['processed'],sx,sy,b,b,780,False))
    MAP['focus']=dict(image=iid,ref_id=j,reference=[gx,gy],before=locs[0],after=locs[1],
        crop=rect,nm_per_pixel=nm,fullHD=[u,v],bar=.5/nm*1920/w,close=[sx,sy,b])
    print(iid,'reference',j,'before and after',locs)
def simulations():
    tab=rows(RES/'test/images.csv')
    ids=[r['image_id'] for r in tab]
    assert len(set(ids))==4596
    assert len(set(r['group_id'] for r in tab))==383
    source=ids[:12]
    assert source==[f'particlelocseg-ladder-00030-noise-{k:02}' for k in range(12)]
    for i,ii in enumerate(source):
        shot(f'noise{i}',frame(ii),0,0,128,128,384)
    MAP['strip']=source
    f=frame(source[3])
    raw=f['det']
    k=29
    assert k in f['pairs'][:,0]
    x,y=np.rint(raw['xy'][k]).astype(int)
    patch=make_patches(raw)[k:k+1]
    assert np.allclose(patch.reshape(9,9),np.clip(raw['processed'][y-4:y+5,x-4:x+5],0,1))
    shot('area',f,int(x-29),int(y-29),59,59,944)
    p=patch.reshape(9,9)
    record('patch',display(p,0,0,9,9,720,False))
    masks=[res.transform(patch).reshape(9,9)[1:8,1:8] for res in RESERVOIRS]
    active=[]
    for i,z in enumerate(masks):
        assert np.all((z==0)|(z==1))
        active.append(int(z.sum()))
        im=Image.new('RGB',(7*90,7*90),DARK)
        d=ImageDraw.Draw(im)
        for yi,xi in np.ndindex(z.shape):
            rect=(xi*90+2,yi*90+2,xi*90+87,yi*90+87)
            d.rectangle(rect,fill=MINT if z[yi,xi] else '#1c353b')
        record('mask'+str(i),im)
    assert active==[3,4,10]
    MAP['patch']=dict(image=source[3],peak=k,xy=raw['xy'][k].tolist(),center=[int(x),int(y)],
                      thresholds=list(T),active=active,features=pixel_x(patch)[0].tolist())
    # One mark for each selected image in score order. Dots are read across rows.
    # This is NOT a paired grid of the same selected images.
    summary=data_json(RES/'test/analysis.json')
    MAP['selection']={}
    for arm in ['confidence','patch','pixelflow']:
        a=summary['methods'][arm]['at_50']
        assert a['accepted_images']==2298 and a['minimum_f1']==.8
        ranked=order([r['s_'+arm] for r in tab],ids)[:2298]
        keep=np.array([float(tab[j]['f1'])>=.8 for j in ranked])
        n=int(keep.sum())
        assert len(keep)-n==a['failures']
        MAP['selection'][arm]=dict(passed=n,failed=len(keep)-n)
        # 48 x 48, six intentionally blank cells. Position gives rank within a method.
        im=Image.new('RGBA',(1440,1440),(0,0,0,0));d=ImageDraw.Draw(im)
        for pos,passed in enumerate(keep):
            x=(pos%48)*30;y=(pos//48)*30
            if passed:d.ellipse((x+4,y+4,x+25,y+25),fill=MINT)
            else:d.polygon([(x+15,y+1),(x+29,y+15),(x+15,y+29),(x+1,y+15)],fill=GOLD)
        record('grid-'+arm,im.resize((864,864),Image.Resampling.LANCZOS))
    m=MAP['selection']
    assert [m[r]['passed'] for r in m]==[1819,2294,2294]
    # Counts in the point-review comparison rederived from the raw arrays.
    with np.load(RES/'test/columns.npz',allow_pickle=False) as cols:
        data={}
        good=cols['matched'].astype(bool)
        k=math.ceil(len(good)*.90)
        for arm in m:
            ix=np.lexsort((cols['column'],cols['image_index'],-cols[arm]))
            n=int((~good[ix[k:]]).sum())
            p=summary['methods'][arm]['points_90']
            assert n==p['flagged_unmatched']
            assert p['flagged_unmatched']+p['flagged_matched']==len(good)-k
            data[arm]=n
        assert [data[r] for r in data]==[22570,33655,33920]
        MAP['review']=dict(total=len(good),flagged=len(good)-k,unmatched=data)
    print('image counts',m,'point counts',MAP['review'])
def experiments():
    stats=data_json(EXTRA/'wei/enhancement/summary.json')
    assert stats['images']==94 and stats['both']==25683
    assert stats['raw']['f1']*2<stats['gaussian']['f1']
    val=tuple(stats[k]['common_mean_px'] for k in ('raw','gaussian'))
    assert [round(v,3) for v in val]==[.977,.654]
    MAP['all_wei']=dict(images=94,both=stats['both'],errors=val,percent_reduction=100*(1-val[1]/val[0]),
        f1=[stats[k]['f1'] for k in ('raw','gaussian')])
    # Different central crops by material, presented as a contact sheet with no shared physical scale.
    montage=['wei-0009','wei-0023','wei-0035','wei-0123','wei-0144','wei-0271','wei-0289','wei-0294','wei-0000']
    for i,sample in enumerate(montage):
        dat,xy=read_field(sample)
        # Display only, same percentile scaling as the starter.
        lo,hi=np.percentile(dat,[1,99]);a=(dat-lo)/max(1e-12,hi-lo)
        h,w=dat.shape
        b=min(128,w,h)
        record('wei'+str(i),display(a,(w-b)//2,(h-b)//2,b,b,360))
    MAP['experimental_sheet']=montage
    hashes=data_json(EXTRA/'verification/release_replay.json')['official_csv_sha256']
    assert len(hashes)==23 and all(len(s)==64 for s in hashes.values())
    MAP['replay']={part:sum(p.startswith(part+'/') for p in hashes) for part in ('pilot','test','experimental','wei')}
    assert list(MAP['replay'].values())==[5,6,6,6]
    print('paired experimental fields',MAP['all_wei'])
def read_field(k):
    from atoms_challenge.data import read_sample
    return read_sample(DATA/'wei',index('wei')[k])
def main():
    crystal()
    simulations()
    experiments()
    MAP['sources']={name:hashlib.sha256((HOME/name).read_bytes()).hexdigest() for name in [
        'results/test/images.csv','results/test/columns.npz','results/test/analysis.json',
        'extra/wei/enhancement/summary.json','extra/verification/release_replay.json']}
    (OUT/'plates.json').write_text(json.dumps(MAP,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
if __name__=='__main__':main()
