"""Second implementation. Checks primary direction independently from raw data.
Also examines individual scales and the analytic tensor difference after scoring.
"""
import numpy as np, cv2, csv, io, json, zipfile, sys
from pathlib import Path
from collections import defaultdict
def tensor(z,filename):
    im=cv2.imdecode(np.frombuffer(z.read(filename),np.uint8),0).astype(float)
    log=[];plain=[]
    for i in range(4):
        # Reflect the outer pixel, then implement the Sobel stencil by slicing.
        t=np.pad(im,1,mode='reflect')
        x=t[:,2:]-t[:,:-2];y=t[2:]-t[:-2]
        x=x[:-2]+2*x[1:-1]+x[2:];y=y[:,:-2]+2*y[:,1:-1]+y[:,2:]
        a,b,c=np.mean(x*x),np.mean(y*y),np.mean(x*y)
        log.append([np.log(a/b),np.log((a+b+2*c)/(a+b-2*c))])
        plain.append([(a-b)/(a+b),2*c/(a+b)])
        im=cv2.pyrDown(im)
    return np.vstack([np.mean(log,axis=0),log,np.mean(plain,axis=0)])
def read(folder,index):
    items=[]
    with zipfile.ZipFile(folder/f'deepfocus_dataset_{index}.zip') as z:
        for name in sorted(p for p in z.namelist() if p.endswith('summary.csv')):
            d=name.rsplit('/',1)[0]
            series='/'.join(d.split('/')[-2:])
            rows=defaultdict(list)
            for x in csv.DictReader(io.TextIOWrapper(z.open(name))):
                if '_pert' in x['fname'] and x['fname'].endswith(('pert5000.png','pert-5000.png')):
                    rows[x['fname'].split('_pert')[0]].append(x)
            for key,bracket in rows.items():
                lo,hi=sorted(bracket,key=lambda x:float(x['wd']))
                assert abs(float(hi['wd'])-float(lo['wd'])-1e-5)<1e-9
                if not float(lo['wd'])<float(lo['target_wd'])<float(hi['wd']):continue
                ans=np.array([float(lo['target_astig'+k])-float(lo['astigm'+k])for k in 'xy'])
                f=tensor(z,d+'/'+hi['fname'])-tensor(z,d+'/'+lo['fname'])
                items.append((series,key,ans/np.linalg.norm(ans),f/np.linalg.norm(f,axis=1,keepdims=True)))
    return items
def results(a,b,k):
    blocks=defaultdict(list)
    for s,_,target,p in a:blocks[s].append(np.outer(p[k],target))
    u,_,vt=np.linalg.svd(np.sum([np.mean(x,axis=0)for x in blocks.values()],axis=0))
    per=defaultdict(list);hits=0;rows=[]
    for s,key,goal,q in b:
        pred=q[k]@u@vt
        dot=pred@goal
        per[s].append(dot)
        correct=int(sum(pred*goal>0));hits+=correct
        rows.append([s,key,*goal,*pred,dot,correct])
    return rows,dict(per={s:np.mean(x)for s,x in per.items()},mean=float(np.mean([np.mean(x)for x in per.values()])),hits=hits)
if __name__=='__main__':
    cv2.setNumThreads(1)
    directory,out=map(Path,sys.argv[1:]);out.mkdir(exist_ok=False)
    train,test=read(directory,0),read(directory,2)
    assert (len(train),len(test))==(55,29)
    report={}
    for i,k in enumerate(['multiscale','native','half','quarter','eighth','tensor']):
        rows,r=results(train,test,i);report[k]=r
        print(k,r['mean'],r['hits'],flush=True)
        if i==0:
            with (out/'pairs.csv').open('w',newline='')as f:
                w=csv.writer(f);w.writerow(['series','setting','truth_x','truth_y','pred_x','pred_y','cosine','sign_hits']);w.writerows(rows)
            saved=json.loads(Path(__file__).with_name('decision.json').read_text())
            for s,x in r['per'].items():assert abs(x-saved['blocks']['primary']['series'][s]['pair'])<2e-5
            assert r['hits']==sum(x['pair']for x in saved['sign'].values())
    (out/'second.json').write_text(json.dumps(report,indent=2))

