from trials import *
from train_stop import export
from sklearn.ensemble import ExtraTreesClassifier
def smoke():
    rng=np.random.default_rng(202612)
    X=rng.normal(size=(500,96)).astype('float32');Y=rng.integers(0,2,size=500)
    clf=ExtraTreesClassifier(n_estimators=16,max_depth=8,random_state=1).fit(X,Y)
    state=export(clf)
    np.testing.assert_allclose(score(state,X),clf.predict_proba(X)[:,1],rtol=0,atol=1e-12)
    net={'mu':np.zeros(36),'sd':np.ones(36)}
    for k,(a,b)in enumerate([(36,8),(8,4),(4,3)]):
        net['W'+str(k)]=rng.normal(size=(a,b));net['b'+str(k)]=rng.normal(size=b)
    n=0
    for noise in (False,True):
        for i in range(150):
            start=tuple(map(int,rng.integers(-3,4,3)));cache={}
            def frame(p,t):
                if not noise:t=0
                if (p,t)not in cache:cache[p,t]=rng.standard_normal(19)
                return cache[p,t]
            base=trace(start,3,frame,net,25)
            poss=list(opportunities(start,3,frame,base))
            for arm in RULES:
                if arm=='fixed':
                    assert trace(start,3,frame,net,24)[0][1]<=24
                    n+=1
                    continue
                row,*_=trace(start,3,frame,net,25,arm,state)
                if arm=='cache'and not noise:
                    assert row[0]==base[0][0] and row[1]<=base[0][1]
                if arm not in ('combined','late','cache'):
                    result=base[0]
                    for at,x,a,b,w in poss:
                        if stop(arm,score(state,x),a,b,w,x):
                            result=outcome(start,3,*base[1:],at,False,True,score(state,x));break
                    assert row==result,(row,result)
                n+=1
    print(n,'online and prefix policy checks plus forest conversion passed')
if __name__=='__main__':smoke()
