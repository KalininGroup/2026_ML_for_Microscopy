"""New, deterministic diagnostic draws after freeze. No external test data."""
from smoke import generate, validate, np, linear_sum_assignment
from measure import save
import candidate

def replay():
    results=[]
    for seed in (32819,61803,41747):
        for mode,k in [('noise',0),('gaps',4),('texture',4),('single',3),('jump',3),('decoy',2)]:
            data,truth=generate(24,k,seed,mode)
            p,m,e=validate(data)
            # A jump labels separate before/after segments. Also report
            # any column spanning both sides in the absence of continuity.
            if mode=='jump':
                truth=np.concatenate((truth,truth),axis=1)
                truth[:12,k:]=np.nan
                truth[12:,:k]=np.nan
            if mode=='single':
                # Identical maps under two stories: keep each emitter, or
                # replace it in place at half time with an equal emitter.
                q,n=candidate.predict(data.copy())
                assert np.array_equal(n,m) and np.allclose(p,q,equal_nan=True)
            d=np.linalg.norm(p[:,:,None,:]-truth[:,None,:,:],axis=3)
            count=(d<=4).sum(axis=0)
            i,j=linear_sum_assignment(-count)
            good=int(count[i,j].sum())
            err=d[:,i,j]
            keep=m[:,i]
            present=np.isfinite(truth[:,:,0])
            absent=(keep & ~present[:,j]).sum()
            spans=(m[:12].any(0)&m[12:].any(0)).sum()
            results.append(dict(seed=seed,mode=mode,expected=truth.shape[1],found=m.shape[1],observations=m.sum(),
                true_visible=present.sum(),within4=good,extra_or_wrong=m.sum()-good,false_in_gap=absent,
                median_px=np.nanmedian(err) if np.isfinite(err).any() else '',spanning_ids=spans,
                registered=sum(a[-1] for a in e['drift'])))
            print(results[-1])
    save('synthetic.csv',results)

if __name__=='__main__':replay()
