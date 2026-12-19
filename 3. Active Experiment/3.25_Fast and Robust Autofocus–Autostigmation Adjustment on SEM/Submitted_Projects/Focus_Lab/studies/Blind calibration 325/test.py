from environment import *
from calibration import policy,baseline,measure_map
def toy():
    p=np.array([2,4,8]);old=p.copy()
    m=np.array([[.6,.8],[.8,-.6]])
    def f():
        v=p[0]*m@p[1:]
        a=np.zeros(19)
        a[1:17]=np.tile([v[0],0,v[1],0],4)
        return a
    def move(d):p[:]+=d;return f()
    mat,last=measure_map(f(),move,np.eye(2))
    np.testing.assert_allclose(mat,-m)
    assert np.array_equal(p,old) and np.array_equal(last,f())
def test():
    toy()
    net,mat=loadmodel()
    from signals import read
    a=read('vol_01');m=len(a)//2
    for start in itertools.product([-1,1],repeat=3):
        def get(pos,i):return a[tuple(t+m for t in pos)]
        for rule in ['plain','agreement']:
            old=run(start,get,net,mat,rule,baseline)
            new=run(start,get,net,mat,rule,policy)
            assert all(old[k]==new[k]for k in old)
        for rule in ['flip','auto','sham','negated']:
            r=run(start,get,net,mat,rule,policy)
            assert r['requests']<=25
    print('Toy sign test and recorded development-path parity OK')
if __name__=='__main__':test()

