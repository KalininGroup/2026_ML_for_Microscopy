"""Blind inference consumes an allow-listed manifest. No labels or training images."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
import sys,csv,json,io,zipfile,tempfile,hashlib,argparse,re,math,traceback
from collections import Counter
import numpy as np
from PIL import Image
from submission_format_validator import validate,decode
HERE=Path(__file__).resolve().parent
W=HERE/'runtime'
def check(t):
 L=np.array(t['lattice'],float);x=np.array(t['frac'],float);e=t['elements']
 if L.shape!=(3,3) or not len(e) or x.shape!=(len(e),3) or not np.isfinite(L).all() or not np.isfinite(x).all() or np.linalg.det(L)<=1e-6 or np.any((x<0)|(x>=1)):raise ValueError('invalid structure')
 d=x[:,None]-x
 if np.min(np.linalg.norm((d-d.round())@L,axis=2)+np.eye(len(e)))<.2:raise ValueError('overlapping sites')
def poscar(t):
 check(t)
 vec=lambda v:' '.join('%.16g'%a for a in v)
 e=t['elements'];c=Counter(e)
 lines=['System','1.0',*map(vec,t['lattice']),' '.join(c),' '.join(map(str,c.values())),'direct']
 lines.extend(vec(x)+' '+s for s in c for a,x in zip(e,t['frac']) if a==s)
 out=r'\n'.join(lines)
 u=decode(out)
 if Counter(s.specie.symbol for s in u)!=c or not np.allclose(u.lattice.matrix,t['lattice']):raise ValueError('round trip')
 return out
def package(rows,ids,path):
 if len(ids)!=len(set(ids)) or not ids or set(rows)!=set(ids):raise ValueError('ID coverage')
 s=io.StringIO();w=csv.writer(s);w.writerow(['id','prediction'])
 for i in ids:w.writerow([i,poscar(rows[i])])
 with tempfile.TemporaryDirectory(dir=path.parent) as d:
  p=Path(d)/path.name
  with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED) as z:z.writestr(path.stem,s.getvalue())
  if validate(p,ids)!=len(ids):raise ValueError('ZIP verification')
  os.replace(p,path)
def reduce_formula(q):
 from pymatgen.core import Element
 pairs=re.findall(r'([A-Z][a-z]?)([0-9]*)',q)
 if not pairs or ''.join(a+b for a,b in pairs)!=q:raise ValueError('require isolated formula')
 counts=Counter()
 for a,b in pairs:counts[Element(a).symbol]+=int(b or 1)
 if min(counts.values())<1:raise ValueError('nonpositive stoichiometry')
 g=math.gcd(*counts.values())
 return ''.join(a+str(counts[a]//g) for a in sorted(counts))
def estimate(obs,lib):
 # Image-only control. Nearest training metric and projected multiplicity, no sample identifier.
 def feature(L,m):
  L=np.array(L)[:2,:2];a,b=sorted(np.linalg.norm(L,axis=1))
  return np.array([np.log(a),np.log(b),abs(L[0]@L[1])/(a*b),.25*np.log(max(1,m))])
 candidates=[feature(r['L'],len(r['uv'])) for r in obs[:3]]
 items=list(lib.values());X=np.stack([feature(t['L'],t['M']) for t in items])
 d=np.min([np.linalg.norm(X-v,axis=1)+.03*j for j,v in enumerate(candidates)],axis=0)
 return reduce_formula(''.join(items[d.argmin()]['names']))
def infer(image,q,mode):
 from engine import generate_candidates,physical,finish,query,pd,standard,lib,make_frame,fields,info,calc,joblib,dest,infer as rank
 from pymatgen.core import Lattice
 data=generate_candidates(image,q)
 if not q:
  q=estimate(data['periods'],lib)
  data=generate_candidates(image,q,{'observations':data['periods']})
 base,strings=physical(data,-1);raw=list(map(json.loads,strings));p=finish(pd.DataFrame(base))
 candidates,idx=query(raw,p,image)
 ranked=[]
 if mode=='ML2':
  try:
   aux=pd.DataFrame(calc(image,raw,3),columns=['sample_id','candidate_id',*info]).drop(columns='seed_area')
   x=make_frame(p.merge(aux,on=['sample_id','candidate_id']),pd.DataFrame(idx,columns=fields));x=x[x.valid].reset_index(drop=True)
   bundle=joblib.load(dest/'400'/'frozen.joblib')
   for model in bundle[0][:2]:model.n_jobs=1
   _,scores,_=rank(x,bundle);ranked.append((x.uid[scores[bundle[2]].idxmax()],'ML2'))
  except Exception:traceback.print_exc()
 ranked += [(t['uid'],label) for tag,label in [('BH3','B3+H3'),('B3','B3')] for t in candidates if t['uid'].endswith('_'+tag)]
 for uid,label in ranked:
  t=next(t for t in candidates if t['uid']==uid)
  if not t['valid']:continue
  c=t['c'];L,f=standard(np.array(t['L']),np.c_[np.array(t['xy'])%1,(.5+np.array(t['z'])/c)%1])
  out=dict(lattice=[[float(a),float(b),0] for a,b in L]+[[0,0,c]],frac=f.tolist(),elements=t['elements'],uid=uid,scorer=label,formula=q)
  try:check(out);return out
  except ValueError:continue
 raise ValueError('No legal B3 fallback')
def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('manifest',type=Path);parser.add_argument('folder',type=Path)
 parser.add_argument('--formula',action='store_true');parser.add_argument('--mode',choices=['H3','ML2'],default='H3')
 parser.add_argument('--final',action='store_true');parser.add_argument('--rules-confirmed',action='store_true')
 a=parser.parse_args()
 if a.final and not a.rules_confirmed:parser.error('Confirm official input and format rules first')
 src=a.manifest.resolve();folder=a.folder.resolve();folder.mkdir(exist_ok=True,parents=True)
 with src.open(encoding='utf-8-sig') as f:
  rd=csv.DictReader(f)
  if rd.fieldnames!=['id','image']+(['formula'] if a.formula else []):raise ValueError('Use only id,image and optional reduced formula from permitted question')
  rows=list(rd)
 ids=[r['id'] for r in rows]
 if len(ids)!=len(set(ids)) or any(not i.strip() for i in ids) or (a.final and len(ids)!=352):raise ValueError('unexpected or duplicate IDs')
 os.chdir(W);sys.path[:0]=[str(W),str(W/'15_integrated_prediction'),str(W/'00_baseline')]
 outputs={};fail=[]
 version=hashlib.sha256((HERE/'model_manifest.json').read_bytes()+Path(__file__).read_bytes()).hexdigest()
 for i,r in enumerate(rows):
  key=r['id']
  try:
   raw=(src.parent/r['image']).read_bytes();q=reduce_formula(r['formula']) if a.formula else None
   signature=hashlib.sha256(raw+json.dumps([q,a.mode,version]).encode()).hexdigest()
   p=folder/(hashlib.sha256(key.encode()).hexdigest()+'.json')
   if p.exists():
    t=json.loads(p.read_text())
    if t['signature']!=signature or key!=t['id']:raise ValueError('Input or model changed. Use fresh directory')
    check(t)
   else:
    im=np.asarray(Image.open(io.BytesIO(raw)))
    if im.shape!=(256,256) or im.dtype!=np.uint8:raise ValueError('Expected raw 256x256 uint8 single channel')
    t=infer(im.astype(float),q,a.mode);t.update(id=key,signature=signature,conditioned=bool(q))
    poscar(t);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(t,allow_nan=False));os.replace(tmp,p)
   outputs[key]=t;print(i+1,t['scorer'],flush=True)
  except Exception as ex:fail.append([i,str(ex)]);traceback.print_exc()
 (folder/'failures.log').write_text(json.dumps(fail))
 if fail:raise SystemExit('Unresolved rows. No archive generated.')
 package(outputs,ids,folder/('submission.csv.zip' if a.final else 'validation_only.csv.zip'))
if __name__=='__main__':main()
