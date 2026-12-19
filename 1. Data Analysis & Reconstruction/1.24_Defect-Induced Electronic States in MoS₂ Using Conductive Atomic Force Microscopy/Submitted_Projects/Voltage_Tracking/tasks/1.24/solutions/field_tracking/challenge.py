"""Counterexample to identity, and a decomposition of paired errors."""
import numpy as np
from models import P,track,landmarks,norm
from measure import assess,paired,write_csv
from pathlib import Path
import json

def substitute():
    rng=np.random.default_rng(535124)
    y,x=np.indices((256,256))
    def frame(i):
        # Both true objects disappear at index 24 and unrelated copies emerge nearby.
        d=[0,0] if i<24 else [3,2]
        z=rng.normal(0,.04,y.shape)+rng.normal(0,.025,(1,256))
        for a,b in P+d:
            z-=.8*np.exp(-((y-a)**2+(x-b)**2)/54)
        return z.astype('float32')
    movies=[np.stack([frame(i) for i in range(40)]) for _ in range(2)]
    pred,obs,both=track(movies[0])
    marks=np.array([landmarks(m) for m in movies[1]])
    gate=both[:,None]&(norm(pred['forward']-pred['reverse'])<=2)&(abs(marks[:,:,2])>=5)
    gate&=(obs[:,:,3]==np.sign(marks[:,:,2]))&(norm(pred['fusion']-marks[:,:,:2])<=4)
    ok=paired(gate).all(0)&assess(movies[0],pred['fusion'],np.zeros(40,bool))['passed']
    return dict(present=int(ok[:12].sum()),present_total=24,impostors=int(ok[12:].sum()),impostor_total=16)
def breakdown():
    data=np.load('field.npy',mmap_mode='r')
    motions=np.load('motion.npz')
    out=[]
    for name in ['raw','assignment','fusion']:
        d=assess(data[:,6],motions[name],np.zeros(82,bool))
        for j,k in np.ndindex(41,2):
            a,b=2*j,2*j+1
            r=dict(method=name,V=(20-j)/10,track=k,first=a+24,motion_px=norm(d['pos'][a,k]-d['pos'][b,k]))
            for tag in ('current','background','contrast'):
                r[tag+'_a']=float(d[tag][a,k])
                r[tag+'_b']=float(d[tag][b,k])
                r[tag+'_diff']=r[tag+'_a']-r[tag+'_b']
            assert abs(r['current_diff']-r['background_diff']-r['contrast_diff'])<2e-6
            out.append(r)
            if j==1 and k==0:print(r)
    write_csv('components.csv',out)
if __name__=='__main__':
    report=substitute()
    print(report)
    Path('substitute.json').write_text(json.dumps(report,indent=2))
    breakdown()
