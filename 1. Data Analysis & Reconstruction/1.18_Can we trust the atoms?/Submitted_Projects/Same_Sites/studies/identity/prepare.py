"""Make local, reproducible input blocks from the earlier archives. No new scores."""
from pathlib import Path
import csv,sys,hashlib,os,json,shutil,datetime
import numpy as np
root=Path(__file__).parent.resolve()
orig=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else root.parents[1]/'Pair-118'
ev=orig/'evidence'
old=ev/'Learned'
study=orig/'study'
scores=study/'outputs'
out=root/'inputs'
out.mkdir(exist_ok=True)
def H(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(p):return json.loads(p.read_bytes())
def rows(p):
 with open(p,encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
assert H(study/'Lock.json')=='e8060acd9b15aa4285a20c32a37c6aebe0d6c39899e3096ea2de621f77551fcb'
for n,h in get(study/'Lock.json')['evidence'].items():assert H(ev/n)==h
for n,h in get(study/'Archive.json')['files'].items():assert H(study/n)==h
os.environ['PAIR_EVIDENCE']=str(ev);os.environ['PAIR_OUTPUT']=str(scores)
sys.path.insert(0,str(study))
import base
sys.path.insert(0,str(study))
import sources,score
assert Path(score.__file__).parent==study
index=rows(old/'index.csv')
assert {r['group_id']for r in index if r['dataset']=='dev'}.isdisjoint({r['group_id']for r in index if r['dataset']=='synthetic'})
digestset={}; sizes={}
for ds in ['dev','synthetic','experimental','wei','blur','bfo']:
    print('pack',ds,flush=True)
    split=out/ds
    split.mkdir(exist_ok=True)
    def dump(fn,**kw):
        assert all(not np.asarray(v).dtype.hasobject for v in kw.values())
        with (split/fn).open('xb') as f:np.savez_compressed(f,**kw)
    entries=[]
    shapes=[];pix=[];ref=[];prov=[]
    names=[r for r in index if r['dataset']==ds]
    if ds=='bfo':
        folder=scores/'external'
        records=get(folder/'detector.json')['files']
        names=[dict(image_id=x['id'],group_id=base.group(x['id']),material=base.group(x['id']),noise='',nm='')for x in records]
        origin=get(folder/'registration.json')['origin']
        assert origin==1.
    for i,r in enumerate(names):
        n=r['image_id']
        if ds=='bfo':
            f=folder/(n+'.npz')
            assert H(f)==records[i]['source']
            with np.load(f,allow_pickle=False)as data:
                im=data['image'];rc=data['rc']-origin
                xy=rc[((rc>=0)&(rc<640)).all(1)][:,::-1].copy()
        else:
            f=ev/r['file']
            with np.load(f,allow_pickle=False)as data:im=data['image'];xy=data['xy']
            for a,k in [(im,'input_hash'),(xy,'reference_hash')]:
                assert hashlib.sha256(a.tobytes()).hexdigest()==r[k]
        assert im.ndim==2 and xy.shape[1]==2 and np.isfinite(im).all() and np.isfinite(xy).all()
        shapes.append(im.shape);pix.append(im.reshape(-1));ref.append(xy)
        prov.append([n,H(f)])
        entries.append({k:r[k] for k in ['image_id','group_id','material','noise','nm']})
    def cat(seq):return dict(values=np.concatenate(seq),cut=np.cumsum([0]+[len(a)for a in seq]))
    dump('images.npz',shape=shapes,**cat(pix))
    dump('reference.npz',**cat(ref))
    sizes[ds]=[len(names),len(set(r['group_id']for r in names))]
    (split/'index.json').write_text(json.dumps(entries),encoding='utf8')
    (split/'files.json').write_text(json.dumps(prov),encoding='utf8')
    for tag in ['unet','starter']:
        raw=[];sm=[];ass=[];edges=[];links=[]
        if ds!='bfo':dec=sources.old_labels(ds,tag)
        for i,((n,g,A,B),(name,p)) in enumerate(zip(sources.fields(ds,tag),score.readpred(ds,tag),strict=True)):
            assert n==name==entries[i]['image_id'] and g==entries[i]['group_id']
            if ds=='bfo':y,ids=sources.labels_ext(n,A,B,origin)
            else:y,ids,_=next(dec)
            assert np.array_equal(y,ref[i])
            assert ids.shape==(len(y),2)
            for k,pts in enumerate([A,B]):
                perm=ids[:,k];ix=perm>=0
                assert len(set(perm[ix].tolist()))==ix.sum()
                assert np.all(np.linalg.norm(pts[perm[ix],:2]-y[ix],axis=1)<=2.00000000001)
            raw.append(A);sm.append(B);ass.append(ids)
            edges.append(p['e']);links.append(p['link'])
        assert len(raw)==len(names)
        dump(tag+'.npz',raw=np.concatenate(raw),sm=np.concatenate(sm),r=np.cumsum([0]+list(map(len,raw))),b=np.cumsum([0]+list(map(len,sm))),e=np.concatenate(edges),link=np.concatenate(links),cut=np.cumsum([0]+list(map(len,links))))
        dump(tag+'-assign.npz',**cat(ass))
    for f in split.iterdir():digestset[f.relative_to(out).as_posix()]=H(f)
    print(ds,sizes[ds],len(ref),flush=True)
assert sum(k[0]for k in sizes.values())==6127
(out/'HASHES.json').write_text(json.dumps(dict(files=digestset,counts=sizes),indent=2),encoding='utf8')
print(H(out/'HASHES.json'))
