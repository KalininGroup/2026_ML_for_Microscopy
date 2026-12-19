from trials import *
import pandas as pd,itertools
M=['exact','strict','exit','exterior','requests','acquired','travel','double','penalized','gain','loss','new_exit','saved','success_at_15','success_at_20','changed','stopped','stopped_wrong']
def metrics(group,ref,starts,h,cap):
    g=group.copy()
    assert np.array_equal(starts,g[['z','x','y']])
    lut=np.array(list(itertools.product(range(-2,3),repeat=3)),dtype=np.int16)
    ids=np.frombuffer(b''.join(bytes.fromhex(p).ljust(cap-1,b'\x3e')for p in g.path),np.uint8).reshape((-1,cap-1))
    valid=ids!=62;steps=valid.sum(1);ix=np.arange(cap-1)[None,:]
    assert np.array_equal(valid,ix<steps[:,None])and np.array_equal(steps+1,g.requests)
    move=lut[ids]
    assert np.array_equal((move!=0).sum(axis=2),valid.astype(int))
    pos=starts[:,None,:]+move.cumsum(1);r=abs(pos).max(2)
    assert not ((r>h+2)&(ix<steps[:,None]-1)).any()
    assert np.array_equal(((r>h)&(r<=h+2)&valid).sum(1),g.synthetic)
    assert np.array_equal(r[:,-1]>h+2,g.outcome=='left_area')
    assert np.array_equal(abs(pos[:,-1]).sum(1),g.error)
    assert np.array_equal(r[:,-1]==0,g.outcome=='success')
    g['exact']=g.outcome=='success'
    g['strict']=g.exact&(g.synthetic==0)
    g['exit']=g.outcome=='left_area'
    g['exterior']=g.synthetic>0
    g['acquired']=g.requests-g.exit.astype(int)
    g['double']=(abs(move).max(2)==2).sum(1)
    g['travel']=abs(move).sum((1,2))
    g['penalized']=np.where(g.exact,g.requests,cap)
    g['gain']=g.exact&(ref.outcome!='success')
    g['loss']=~g.exact&(ref.outcome=='success')
    g['new_exit']=g.exit&(ref.outcome!='left_area')
    g['changed']=g.path!=ref.path
    g['saved']=ref.requests-g.requests
    g['success_at_15']=g.exact&(g.requests<=15)
    g['success_at_20']=g.exact&(g.requests<=20)
    g['stopped_wrong']=(g.stopped>0)&~g.exact
    return g
