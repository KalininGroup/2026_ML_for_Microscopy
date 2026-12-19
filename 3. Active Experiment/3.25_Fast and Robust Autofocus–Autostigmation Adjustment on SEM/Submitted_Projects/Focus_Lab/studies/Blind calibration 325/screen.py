"""Development only. Oracle comparisons are deliberately infeasible controls, never candidates."""
from evaluate import *
class Oracle:
    __array_priority__=1000
    def __init__(self,pos,polarity):self.pos=pos;self.polarity=polarity
    def __rmatmul__(self,delta):
        return -self.polarity*np.sign(self.pos[1:])
def oracle(orientation,start):
    def control(first,buy,net,mat,rule,out,cap):
        pos=np.array(start)
        def move(d):
            pos[:]+=np.array(d)
            return buy(d)
        tune_focus(first,move,cap,'agreement',net,Oracle(pos,orientation),None,Counter())
    return control
def study(idx):
    assert 0<=idx<=3
    rows=[]
    for mag in (250000,500000):
        scene=Scene(idx,mag)
        net,mat=loadmodel()
        stencil=[(0,0,0)]+[tuple(a*j for j in v)for v in [(1,0,0),(0,1,0),(0,0,1)]for a in (-1,1)]
        obs=[]
        for t in range(3):
            scene.reset(100+t)
            obs.append([scene.get(p,0)[[17,0]].tolist() for p in stencil])
        mean=np.mean(obs,axis=0)
        higher=np.sum(mean[1:]>mean[0],axis=0)
        trials=[]
        for j,start in enumerate(starts()[:16]):
            scene.reset(j)
            trials.append([run(start,scene.get,net,mat,'agreement',oracle(pol,start),cap=25)for pol in (1,-1)])
        hit=[sum(pair[k]['exact']for pair in trials)for k in range(2)]
        rows.append(dict(field=scene.name,mag=mag,weak_better=int(higher[0]),multi_better=int(higher[1]),correct=hit[0],inverted=hit[1]))
        with (D/'development'/(scene.name+str(mag)+'.json')).open('x')as f:json.dump(dict(stencil=stencil,observations=obs,trials=trials),f)
    return rows
if __name__=='__main__':
    (D/'development').mkdir(exist_ok=False)
    with ProcessPoolExecutor(4)as pool:rows=[r for g in pool.map(study,range(4))for r in g]
    with (D/'screen.csv').open('x',newline='')as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(rows)
    print('oracle minus inverted',sum(q['correct']-q['inverted']for q in rows)/128)

