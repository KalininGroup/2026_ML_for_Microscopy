import numpy as np
from scenes import LEVELS

def generate(seed):
    for i, sub in enumerate(np.random.SeedSequence(seed).spawn(24)):
        rng=np.random.default_rng(sub)
        group=f"s{seed}-g{i:02}"
        t=i%4
        pitch=rng.uniform(4.5,5.7) if t>=2 else rng.uniform(7,10)
        grid=np.indices((23,23)).reshape(2,-1).T-11
        a=rng.uniform(0,np.pi/2)
        c,s=np.cos(a),np.sin(a)
        shear=.2*(-1)**(i//4) if t in (1,3) else 0
        q=grid@np.array([[1.,shear],[0,1.]])@np.array([[c,s],[-s,c]])*pitch+rng.uniform(29,34,2)
        q+=rng.normal(0,.28,q.shape)
        inside=np.linalg.norm(q-31.5,axis=1)<rng.uniform(23,30)
        occ=rng.random(len(q))>(.35 if t in (0,3) else .1)
        vacant=q[inside & ~occ]
        q=q[inside & occ]
        amp=rng.uniform(.72,1.15,len(q))
        weak=list(range(0,len(q),3)) if t>=2 else []
        amp[weak]*=.38
        y,x=np.indices((64,64))
        w=rng.uniform(.95,1.32)
        clean=sum(h*np.exp(-((x-u)**2+(y-v)**2)/(2*w*w)) for (u,v),h in zip(q,amp))
        clean+=.10+.09*x/64
        for k,sd in enumerate(LEVELS):
            im=clean+sd*rng.normal(size=clean.shape)
            yield dict(image_id=f"{group}-{k}",group_id=group,noise_level=str(sd),
                family="crowded" if t>=2 else "regular",cohort=("vacancies","shear","weak_crowded","combined")[t],
                weak=weak,vacant=vacant.tolist(),shear=shear),im,q
