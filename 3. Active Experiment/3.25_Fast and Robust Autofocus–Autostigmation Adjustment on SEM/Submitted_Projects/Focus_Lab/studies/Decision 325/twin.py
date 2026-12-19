"""Independent, local software simulation. No live MCP endpoint or hardware calls."""
import os,sys,time,hashlib
from pathlib import Path
import numpy as np,cv2
sys.path.insert(0,str(Path(os.environ["ED325"])/"payload/sem"))
from sem_twin.instrument import GeminiSemTwin
from sem_twin.specimen import STUBS

def setup(idx,seed,mag):
    t=GeminiSemTwin(column_model='first-order',seed=seed,hub=False,real_page=None)
    assert not t.real_mode and not t.hub and t.real is None
    t.drift_enabled=False
    t._stop.set()
    time.sleep(.12)
    name,x,y,r=STUBS[idx]
    t.st.stage.update(x=x/1000.,y=y/1000.,t=0.,r=0.)
    t.st.mag=mag
    t.st.hidden.update(ap_x=0.,ap_y=0.,sa_x=0.,sa_y=0.)
    t.st.stig_x=t.st.stig_y=0.
    return t
def frame(t,wd,x,y,seed,s=388):
    assert not t.real_mode and t.real is None
    t.st.wd=wd
    t.st.stig_x=x;t.st.stig_y=y
    t.rng=np.random.default_rng(seed)
    im,z=t.render(s,s,wd_offset=0.,reuse=True)
    return im,z
if __name__=='__main__':
    cv2.setNumThreads(1)
    t=setup(2,953,50000)
    wd=t.true_wd();print('test',wd,t.field_width(),t.st.stage,t.st.hidden)
    a,b=frame(t,wd,0,0,10)
    print(a.shape,a.std(),{k:v for k,v in b.items() if k in ('true_wd_m','stub','defocus_m','pixel_nm')})
    for i,d in enumerate([(0,0,0),(2e-6,0,0),(0,4,0),(0,0,4)]):
        start=time.perf_counter();c,_=frame(t,wd+d[0],d[1],d[2],10)
        print(d,c.std(),np.abs(a.astype(float)-c).mean(),time.perf_counter()-start)

