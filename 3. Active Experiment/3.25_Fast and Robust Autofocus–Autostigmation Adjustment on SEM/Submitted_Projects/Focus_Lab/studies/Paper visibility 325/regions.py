"""Selection uses a single paid image. No pose, geometry, material or reference enters."""
from base import *
def select(img):
    values=local(img)
    scores={k:float(v[0]) for k,v in values.items() if k!='full'}
    floors={k:float(noise_floor(patch(img,k))) for k in scores}
    best=max(scores,key=lambda k:scores[k]-floors[k])
    floor=float(noise_floor(img))
    norm=max(floor,1e-10)
    ratio=values['full'][0]/norm
    return dict(best=best,rawbest=max(scores,key=scores.get),worst=min(scores,key=lambda k:scores[k]-floors[k]),low=float(ratio<2),ratio=ratio,peak=scores[best]/norm,density=scores[best]/max(1e-10,values['full'][0]),floor=floor)
def fixed_random(j,idx,site):
    return str(np.random.default_rng([81000,j,idx,site]).choice(sorted(set(WINDOWS)-{'full'})))
def plan(a,j,idx,site):
    d=select(a)
    arms=dict(full='full',centre='11',random=fixed_random(j,idx,site),weakest=d['worst'],auto=d['best'],conditional=d['best'] if d['low'] else 'full',unadjusted=d['rawbest'])
    arms.update({'tile'+k:k for k in WINDOWS if k!='full'})
    return arms,d

