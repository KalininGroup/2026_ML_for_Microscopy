"""Independent software-only brackets. No live endpoint. Truth used by evaluator only."""
from shared import *
from twin import frame,setup,STUBS
from focus_first import anis
from concurrent.futures import ProcessPoolExecutor
def job(idx):
    out=[]
    mat=np.array(json.loads((P/'code/align.json').read_text())['date']['vol_01'])
    for mag in (250000,500000):
        t=setup(idx,771+idx,mag)
        assert not t.real_mode and not t.hub and t.real is None
        name=STUBS[idx][0]
        _,truth=frame(t,t.true_wd(),0,0,29004)
        wd=truth['true_wd_m'];sx=-t.st.hidden['stig_x'];sy=-t.st.hidden['stig_y']
        assert np.allclose([wd,sx,sy],json.loads((V/'sim/3'/(name+str(mag)+'.json')).read_text())['reference'],atol=1e-10,rtol=0.)
        # Same four synthetic geometries, axis, polarity and repeats at both magnifications.
        for axis in (0,1):
            for sign in (-1,1):
                for rep in range(8):
                    seq=[]
                    for z in (-1,0,1):
                        seed=990000+10000*idx+1000*axis+100*(1+sign)+10*rep+z
                        arr,info=frame(t,wd+3e-6*z,sx+6*sign*(axis==0),sy+6*sign*(axis==1),seed)
                        assert info['stub']==name and abs(info['defocus_m']-3e-6*z)<0.05e-6
                        seq.append(one(arr))
                    a,b,c=seq
                    vec=anis(c)-anis(a)
                    mapped=vec@mat
                    out.append(dict(field=name,mag=mag,axis=axis,sign=sign,rep=rep,
                        v0=vec[0],v1=vec[1],mapped=mapped[axis],correct=compare(-sign*mapped[axis],0),
                        weak_peak=int(b[17]>max(a[17],c[17])),ms_peak=int(b[0]>max(a[0],c[0]))))
    return out
if __name__=='__main__':
    validate()
    with ProcessPoolExecutor(2)as pool:rows=[r for g in pool.map(job,range(4))for r in g]
    assert len(rows)==256
    save('cues.csv',rows)
    print(len(rows),'brackets')

