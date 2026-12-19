import numpy as np
from scipy.ndimage import shift
from models import P,track,spots,landmarks
from measure import readings,assess,fits,disk,ring,paired
from synthetic import simulate
def test_sampling():
    rng=np.random.default_rng(42)
    m=rng.normal(size=(256,256)).astype('float32')
    for d in (np.zeros(2),np.array([.173,-2.841]),np.array([3,-4])):
        aligned=shift(m,-d,order=1,mode='nearest')
        for p in P:
            y,x=p
            patch=aligned[y-20:y+21,x-20:x+21]
            a,b,c,s=readings(m,p+d)
            assert abs(a-patch[disk].mean())<1e-6 and abs(b-patch[ring].mean())<1e-6
            assert not s and abs(c-(a-b))<1e-7
    assert fits(np.array([20,235])) and not fits(np.array([19.99,120]))
    pos=np.array([P,P])
    pos[1,1]=[0,10]
    res=assess([m,m],pos,np.zeros(2,bool))
    assert res['flags']['unsupported'].tolist()==[[False,True]]
    assert not res['passed'][0,1] and np.all(res['error']==0)
def test_motion():
    y,x=np.indices((256,256))
    z=sum(np.exp(-((y-a-4)**2+(x-b+6)**2)/50) for a,b in P).astype('float32')
    z+=np.random.default_rng(27).normal(0,.01,z.shape)
    for sign in (-1,1):
        obs=spots(z*sign)
        assert np.allclose(obs[:,:2],[4,-6],atol=.25)
        assert np.allclose(landmarks(z*sign)[:,:2],P+[4,-6],atol=1)
    images=[z]*20
    a,_,both=track(images)
    assert both.all() and np.allclose(a['fusion'][18],P)
    images[1]=np.zeros_like(z)
    b,_,both=track(images)
    assert not both[1] and np.array_equal(a['fusion'][::2],b['fusion'][::2])
    images[6]=np.zeros_like(z)
    c,_,_=track(images)
    assert np.array_equal(b['forward'][:6],c['forward'][:6])
    assert np.array_equal(b['reverse'][7:],c['reverse'][7:])
if __name__=='__main__':
    test_sampling()
    test_motion()
    print('sampling, edge restoration, polarity, return landmarks, lane isolation and direction tests passed')

