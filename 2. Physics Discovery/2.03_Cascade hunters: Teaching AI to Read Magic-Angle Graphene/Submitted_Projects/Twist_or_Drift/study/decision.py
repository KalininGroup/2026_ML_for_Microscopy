"""Profile tests for a one-step change. This module has no input for truth labels."""
import numpy as np
from pairs import neighbours

LAMBDA_GRID=np.r_[0.,.001,.002,.005,.01,.02,.03,.05,.075,.1,.15,.2,.3,.5,1.,2.,np.inf]
def edges(labels,delta=.02):
    links=neighbours(labels,delta)
    i=np.repeat(np.arange(len(links)),[len(t) for t in links])
    return i,np.concatenate(links)

def joint_cost(s,t,i,j):
    # For each source and permitted target material, minimize the two single-map losses.
    free=(s[i].min(1)[None,:]+t[:,j].min(2)).min(1)
    hard=(s[i][None,:,:]+t[:,j]).min((1,2))
    return free,hard

def locked_cost(s,t,i,j):
    k,g=np.unravel_index(s.argmin(),s.shape)
    valid=j[i==k]
    if not len(valid):return np.full(len(t),np.inf)
    return t[:,valid,g].min(1)

def paired_scores(source,target,parent,labels,delta=.02,allow=None,weight=1.):
    """Both hypotheses optimize over materials. Inputs are conditional losses (map, material, gate).

    allow is an optional candidate mask per survey for a pre-defined domain shift.
    The same mask must apply to every measurement associated with the survey.
    """
    assert len(parent)==len(target) and len(labels)==source.shape[1]==target.shape[1]
    ii,jj=edges(labels,delta)
    g0=source.shape[2]//2
    assert target.shape[2]==source.shape[2]
    output={}
    for b in range(len(source)):
        ix=np.flatnonzero(parent==b)
        if not len(ix):continue
        s=np.log(np.maximum(1e-8,source[b].astype(float)))*weight
        t=np.log(np.maximum(1e-8,target[ix].astype(float)))
        ok=np.ones(len(s),bool) if allow is None else allow[b]
        assert ok.shape==(len(s),)
        i0=np.flatnonzero(ok)
        i1,j1=ii[ok[ii]&ok[jj]],jj[ok[ii]&ok[jj]]
        fs,hs=joint_cost(s,t,i0,i0)
        fd,hd=joint_cost(s,t,i1,j1)
        ls,ld=locked_cost(np.where(ok[:,None],s,np.inf),t,i0,i0),locked_cost(np.where(ok[:,None],s,np.inf),t,i1,j1)
        ns=(s[i0,g0][None,:]+t[:,i0,g0]).min(1)
        nd=(s[i1,g0][None,:]+t[:,j1,g0]).min(1)
        i_best=i0[s[i0].min(1).argmin()]
        j_best=i0[t[:,i0].min(2).argmin(1)]
        sl=s[i_best].min()
        tl=t[:,i0].min((1,2))
        aux={'free':fs-fd,'shared':hs-hd,'locked':ls-ld,'nominal':ns-nd,
             'global_angle_delta':np.abs(labels[j_best,0]-labels[i_best,0]),
             'source_loss':np.repeat(sl,len(ix)),'target_loss':tl,
             'free_null':fs,'free_alt':fd,'shared_null':hs,'shared_alt':hd,
             'release_null':hs-fs,'release_alt':hd-fd,'total_release':np.minimum(hs,hd)-np.minimum(fs,fd),
             'source_best':np.repeat(i_best,len(ix)),'target_best':j_best}
        for key,z in aux.items():output.setdefault(key,np.empty(len(target),float))[ix]=z
    return output

def release(scores,lam):
    return (np.minimum(scores['shared_null'],scores['free_null']+lam)
            -np.minimum(scores['shared_alt'],scores['free_alt']+lam))

def nominal_pair(cost_s,cost_t,parent,labels,delta=.02):
    """Same restricted likelihood-ratio comparison using baseline negative correlations."""
    i,j=edges(labels,delta)
    return (cost_s[parent]+cost_t).min(1)-(cost_s[parent][:,i]+cost_t[:,j]).min(1)

def all_independent(outputs):
    return np.column_stack([outputs[k] for k in ('free','shared','nominal','locked','global_angle_delta',
        'release_null','release_alt','total_release','source_loss','target_loss')])
