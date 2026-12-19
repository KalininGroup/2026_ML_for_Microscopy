"""Make offline image windows from raw intensities. No scoring or ranking here."""
from pathlib import Path
import sys, csv, base64, json
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from shared import *
from common import scans
def plain(arr):
    return np.round(arr,4).tolist()
def make():
    with (out/'wei-unet-pairs.csv').open(encoding='utf-8-sig',newline='')as f:
        people=list(csv.DictReader(f))
    assert len(people)==22284
    chosen=[v for v in people if int(v['pixels'])]
    groups={}
    for v in chosen:groups.setdefault((v['id'],v['reason']),[]).append(v)
    examples=[]
    for info,img,(A,B,e,l),(y,ids)in zip(idx('wei'),scans('wei'),predictions('wei','unet'),ground('wei','unet'),strict=True):
        field=info['image_id']
        for (f,reason),pool in groups.items():
            if field!=f:continue
            # One example per outcome per field, in file order. No visual selection.
            record=pool[(len(pool)-1)//2]
            k=int(record['edge']);sites=e[k];x=A[sites,:2]
            assert list(sites)==[int(record['first']),int(record['second'])]
            span=max(48,int(np.ceil(3*np.linalg.norm(x[0]-x[1])))+4)
            cx,cy=np.floor(x.mean(0)-span/2).astype(int)
            left,top=max(cx,0),max(cy,0)
            right,bottom=min(cx+span,img.shape[1]),min(cy+span,img.shape[0])
            view=img[top:bottom,left:right]
            array=np.zeros((span,span),np.uint8)
            lo,hi=np.percentile(view,[1,99])
            array[top-cy:bottom-cy,left-cx:right-cx]=(np.clip((view-lo)/max(1.e-10,hi-lo),0.,1.)*255).astype(np.uint8)
            def clip(m):
                rel=m[:,:2]-[cx,cy]
                return ((rel>=-.5)&(rel<span-.5)).all(1)
            raw=clip(A);ref=clip(y)
            markers=np.flatnonzero(ref)
            lookup=[int(record[v]) for v in ('first_ref','second_ref')]
            # For each matched endpoint show a nearest alternative reference site, if closer.
            lines=[]
            if min(lookup)>=0:
                u,v=lookup
                for a,b in [(u,v),(v,u)]:
                    d=np.linalg.norm(y-y[a],axis=1); d[a]=d[b]=np.inf
                    if reason=="ordering":d[ids[:,0]<0]=np.inf
                    w=int(np.argmin(d))
                    if d[w]<np.linalg.norm(y[a]-y[b]):
                        lines.append(plain(y[[a,w]]-[cx,cy]))
            examples.append(dict(id=field,material=info['material'],why=reason,count=len(pool),edge=k,
                gap=record['raw_gap'],excess=record['reference_excess'],distance=record['furthest_nearest'],
                error=record['smoothed_error'],n=span,box=[int(left-cx),int(top-cy),int(right-left),int(bottom-top)],
                image=base64.b64encode(array.tobytes()).decode(),origin=[int(cx),int(cy)],
                raw=plain(A[raw,:2]-[cx,cy]),pair=plain(x-[cx,cy]),links=plain(B[l[k],:2]-[cx,cy]),
                labels=plain(y[markers]-[cx,cy]),missing=plain(y[markers[ids[markers,0]<0]]-[cx,cy]),
                matched=plain(y[[v for v in lookup if v>=0]]-[cx,cy]),closer=lines))
    assert sum(x['count']for x in examples)==11162
    rawjson=json.dumps(examples,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')
    html=(here/'viewer.template').read_text(encoding='utf8').replace('__EMBED__',rawjson)
    (here/'Inspect.html').write_bytes(html.encode('utf8'))
    print(len(examples),'field and outcome examples,',len(html),'characters')
if __name__=='__main__':make()
