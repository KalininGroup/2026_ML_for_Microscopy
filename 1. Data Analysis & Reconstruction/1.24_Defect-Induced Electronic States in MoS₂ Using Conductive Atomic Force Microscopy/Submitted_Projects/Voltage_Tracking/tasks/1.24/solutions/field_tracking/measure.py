"""Evaluate positions without training on either repeat difference or return current."""
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
import csv, json
from models import predict,P,N,R,anchors,landmarks,norm

theta=np.arange(12)*np.pi/6
controls=np.rint(30*np.stack([np.sin(theta),np.cos(theta)],axis=1))
grid=np.mgrid[-20:21,-20:21]
radius=np.hypot(*grid)
disk=radius<=5
ring=(radius>=12)&(radius<=20)
support=np.concatenate([grid[:,disk],grid[:,ring]],axis=1)
nd=disk.sum()

def fits(x):
    return ((x>=20)&(x<=235)).all(axis=-1)
def readings(image,pos):
    coords=pos[...,None]+support
    samples=map_coordinates(image,np.moveaxis(coords,-2,0),order=1,mode='nearest')
    a=samples[...,:nd].mean(axis=-1)
    b=samples[...,nd:].mean(axis=-1)
    return a,b,a-b,(abs(samples)>=19.99).any(axis=-1)

def paired(v):
    return np.stack((v[::2],v[1::2]))
def assess(images,xy,drift):
    valid=fits(xy)
    # The unbounded phase method has invalid footprints. Restore raw per failed scan.
    pos=np.where(valid[...,None],xy,P)
    positions=pos[:,:,None,:]+np.vstack([np.zeros(2),controls])
    a,b,c,s=map(np.array,zip(*(readings(m,p) for m,p in zip(images,positions))))
    u,v=paired(c)
    ev=np.where(u*v>0,np.minimum(abs(u),abs(v)),0)
    error=abs(u[:, :,0]-v[:, :,0])
    margin=ev[:,:,0]-ev[:,:,1:].max(axis=-1)
    flags={'drift':np.broadcast_to(paired(drift).any(0)[:,None],error.shape),
           'sat':paired(s[:,:,0]).any(0),'edge':~paired(fits(positions)).all(axis=(0,3)),
           'sign':u[:,:,0]*v[:,:,0]<=0,
           'disagree':error>=np.minimum(abs(u[:,:,0]),abs(v[:,:,0])),
           'offset':margin<=0,'unsupported':~paired(valid).all(0)}
    return dict(pos=pos,valid=valid,current=a[:,:,0],background=b[:,:,0],contrast=c[:,:,0],
                error=error,margin=margin,flags=flags,passed=~np.logical_or.reduce(list(flags.values())))

def write_csv(name,rows):
    with open(name,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def run():
    data=np.load('field.npy',mmap_mode='r')
    trace=np.ascontiguousarray(data[:,6])
    ret=np.ascontiguousarray(data[:,7])
    assert np.array_equal(anchors(trace[R]),P)
    pred,obs,both,bad=predict(trace)
    marks=np.array([landmarks(m) for m in ret])
    cycle=norm(pred['forward']-pred['reverse'])
    landmark_ok=abs(marks[:,:,2])>=5
    match_sign=obs[:,:,3]==np.sign(marks[:,:,2])
    identity={'weak_or_geometry':~np.broadcast_to(both[:,None],(N,2)),
              'direction':cycle>2,'return_weak':~landmark_ok,
              'return_sign':~match_sign,'return_distance':norm(pred['fusion']-marks[:,:,:2])>4}
    distances={k:norm(v-marks[:,:,:2]) for k,v in pred.items()}
    for k,v in pred.items():
        assert v.shape==(N,2,2) and np.isfinite(v).all() and (norm(v[:,0]-v[:,1])>40).all()
        assert k=='phase' or fits(v).all()
    results={}
    for channel,images in [('trace',trace),('return',ret)]:
        results[channel]={k:assess(images,v,bad if k in ('local','bounded') else np.zeros(N,bool)) for k,v in pred.items()}
    fusion=results['trace']['fusion']
    flags={k:paired(v).any(0) for k,v in identity.items()}
    flags.update(fusion['flags'])
    usable=~np.logical_or.reduce(list(flags.values()))
    masks=dict(full=np.ones((41,2),bool),native=~results['trace']['phase']['flags']['unsupported'],
               local=results['trace']['local']['passed'],assignment=results['trace']['assignment']['passed'],
               candidate=fusion['passed'],usable=usable)
    masks['same']=masks['local']&masks['assignment']&masks['native']
    masks['shared']=masks['same']&masks['candidate']
    masks['shared_usable']=masks['same']&usable
    rows=[]; links=[]; coordinates=[]; landmark_rows=[]
    for name in pred:
        dist=distances[name]
        for k in (0,1):
            values=dist[landmark_ok[:,k],k]
            landmark_rows.append(dict(method=name,track=k,n=len(values),median=float(np.median(values)),
                                mean=float(np.mean(values)),p90=float(np.quantile(values,.9)),within4=int((values<=4).sum())))
        for i,k in np.ndindex(N,2):
            d=results['trace'][name]
            coordinates.append(dict(method=name,scan=i+24,V=(20-i//2)/10,track=k,
                y=pred[name][i,k,0],x=pred[name][i,k,1],native=d['valid'][i,k],
                sampled_y=d['pos'][i,k,0],sampled_x=d['pos'][i,k,1],
                return_y=marks[i,k,0],return_x=marks[i,k,1],return_z=marks[i,k,2],distance=dist[i,k],
                peak_z=obs[i,k,2]*obs[i,k,3],alternative_ratio=obs[i,k,4],cycle_px=cycle[i,k]))
    for j,k in np.ndindex(41,2):
        i=2*j
        key=dict(first=24+i,track=k,V=(20-j)/10)
        link=dict(**key,**{name:int(m[j,k]) for name,m in masks.items()})
        for ch,methods in results.items():
            for name,d in methods.items():
                col=ch+'_'+name
                link[col]=float(d['error'][j,k])
                link[col+'_pass']=int(d['passed'][j,k])
                link[col+'_a']=float(d['contrast'][i,k])
                link[col+'_b']=float(d['contrast'][i+1,k])
        links.append(link)
        why='|'.join(t for t,v in flags.items() if v[j,k])
        row=dict(**key,usable=int(usable[j,k]),reason=why,margin_nA=fusion['margin'][j,k],
                 max_cycle_px=max(cycle[i:i+2,k]),max_return_px=max(distances['fusion'][i:i+2,k]))
        for field in ('current','background','contrast'):
            a,b=fusion[field][i:i+2,k].astype(float)
            row.update({field+'_a':a,field+'_b':b,field+'_mean':(a+b)/2,field+'_half_range':abs(a-b)/2})
        rows.append(row)
    write_csv('iv.csv',rows)
    write_csv('links.csv',links)
    write_csv('coordinates.csv',coordinates)
    write_csv('landmarks.csv',landmark_rows)
    np.savez_compressed('motion.npz',**pred,obs=obs,cycle=cycle,marks=marks,usable=usable)
    print('masks',{k:int(v.sum()) for k,v in masks.items()},flush=True)
    print('assignment reverse discrepancy',np.max(abs(pred['assignment']-pred['assignment_reverse'])))
if __name__=='__main__': run()

