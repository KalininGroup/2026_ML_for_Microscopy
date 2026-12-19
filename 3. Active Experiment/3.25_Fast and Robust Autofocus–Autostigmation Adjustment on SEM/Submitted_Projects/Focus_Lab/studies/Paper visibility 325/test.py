from acquire import *
from regions import select
def test():
    old.lockcheck()
    a=PAPER+[(0.,0.)]+old.offsets()
    assert min(np.linalg.norm(np.subtract(i,j))for i,j in itertools.combinations(a,2))>8
    for j in [0,1]:
        a=np.load(A/'records'/('paper_'+str(j)+'_0.npy'),allow_pickle=False)
        q,r=plan(a,0,3,j)
        assert np.isclose(np.log(local(a)['full'][0]),one(a)[17],atol=1.e-6)
        for k in q.values():assert np.isfinite(one(patch(a,k))).all()
    net,m=loadmodel()
    for i in range(8):
        s=starts(0)[i]
        def obs(p,k,name):
            assert k<=23
            return np.random.default_rng(i*100+k).normal(size=19)
        assert execute(s,'full',obs,net,m)['path']==execute(s,'11',obs,net,m)['path']
    print('PASS. Archived previews, path budget and field separation.')
if __name__=='__main__':test()

