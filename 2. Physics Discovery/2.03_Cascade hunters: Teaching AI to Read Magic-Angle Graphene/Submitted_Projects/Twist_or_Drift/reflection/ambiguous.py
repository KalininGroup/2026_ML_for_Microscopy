"""Distinguish orientation ambiguity from ties between calibrations."""
from mirror import *
from chreal.engine import nearest_index

def main(a):
    out={}
    for step in (.10,.05,.025):
        lib,info=library(step)
        grid=lib.items[0]['nu']
        for j,p in enumerate(survey()):
            X,v,S,W=geometry(p,False)
            ids=nearest_index(grid,S.nu_cols)
            for piece in np.array_split(np.arange(len(ids)),29):
                np.testing.assert_array_equal(ids[piece],np.argmin(abs(S.nu_cols[piece,:,None]-grid[None,None,:]),axis=-1))
            for i,cfg in enumerate(settings(S)):
                ref=ids[cfg[1]]
                for train in (1,2):
                    test=3-train
                    m=W[train]>0
                    q=W[test]>0
                    same=np.all(ids[:,m]==ref[m],axis=1)
                    matches=np.nonzero(same)[0]
                    miss=(ids[matches][:,q]!=ref[q]).sum(axis=1)
                    name=f'{step}_{p["key"]}_{i}_{train}'
                    local=out[name]=dict(n=len(matches),test=int(q.sum()),identical=int((miss==0).sum()),
                        max_other_rows=int(miss.max()),changed=int((ids[matches][:,q]!=ref[q]).any(0).sum()))
                    if len(matches)>1:print(name,local,flush=True)
                    if step!=.05 or i or j!=3:continue
                    local['evaluation']={}
                    for k in range(3):
                        truth=direct(lib,k,S,cfg)[0].T
                        Z,C,err=scoring(lib,S,[truth],W[:3],a.devices,[k])
                        winner=C[0,train,0]
                        fits=[]
                        for alt in matches:
                            c=(cfg[0],alt,cfg[2])
                            loss,_=cpu(lib,k,S,c,truth)
                            assert np.max(abs(loss[m]))<1e-10
                            fits.append([int(alt),float(np.mean(loss[q]))])
                        record=local['evaluation'][NAME[k]]=dict(identity=list(cfg),
                            fitted=winner.tolist(),in_same_set=bool(winner[0]==cfg[0] and winner[2]==cfg[2] and same[winner[1]]),
                            losses=fits,selected=float(Z[0,train,0,q].mean()),train=float(Z[0,train,0,m].mean()))
                        print(NAME[k],record['in_same_set'],winner,record['selected'],record['train'],flush=True)
    write(a.out,out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--devices',default='0,1,2,3')
    a=p.parse_args()
    a.devices=list(map(int,a.devices.split(',')))
    main(a)
