import sys
from scipy.stats import norm
from inputs import *
from asprec import index as IX

def labels(obs, sw):
    H=obs['H'].copy()
    change=sw[obs['fidx']]
    H[change]=H[change] @ P.OP_SWAP
    return H

def inclusion(obs, sw):
    f,I,s,g=(obs[k] for k in ('fidx','I','sig','g'))
    H=labels(obs,sw)
    uniq,idx=M.unique_index(np.vstack([H,H@P.OP_SWAP]),'2/m')
    own,alt=np.split(idx,2)
    gu=np.zeros(len(uniq)); gu[own]=g; gu[alt]=g
    scale=M.frame_scales(f,I,s,own,len(sw),'sumdet')
    r,q=M.frame_reference_cc(f,own,alt,I,s,I/scale[f],gu,len(sw))
    edges=np.searchsorted(f,np.arange(len(sw)+1))
    use=(r*np.sqrt(np.maximum(np.diff(edges)-1,1))>norm.isf(P.P_REF)) & (r>q)
    cnt=np.bincount(own,minlength=len(uniq))
    overlap=[]
    for a,b in zip(edges,edges[1:]):
        left=cnt-np.bincount(own[a:b],minlength=len(uniq))
        overlap.append(int(np.count_nonzero((left[own[a:b]]>0)&(left[alt[a:b]]>0))))
    return use,r,q,overlap

def merged(obs,sw,used):
    take=used[obs['fidx']]
    H=labels(obs,sw)
    h,i,s,n,_,_=M.process(obs['fidx'][take],H[take],obs['I'][take],obs['sig'][take],nframes=len(sw),
                            laue='2/m',scale='sumdet',weight='model',cerr=P.CERR,reject=P.REJECT)
    return h[n>0],i[n>0],s[n>0],n[n>0]

def table(path,h,i,s,n):
    order=np.lexsort((h[:,2],h[:,1],h[:,0]))
    with path.open('w') as f:
        f.write('h,k,l,I,sigma,n\n')
        for j in order:
            f.write('%d,%d,%d,%.3f,%.3f,%d\n'%(*h[j],i[j],s[j],n[j]))

def orientations(cs,fixed):
    U=np.array([c['U'] for c in cs])
    ids=np.flatnonzero(fixed)
    traces=np.stack([np.einsum('iab,jab->ij',U,F@U[ids]@R) for F in (np.eye(3),IX._RZ) for R in IX._EQUIV]).max(0)
    traces[ids,np.arange(len(ids))]=-10
    ix=traces.argmax(1)
    return ids[ix],np.degrees(np.arccos(np.clip((traces.max(1)-1)/2,-1,1)))

def prepare_tables(out):
    cs,fr,fix,o=inputs()
    a=np.load(out/'assignments.npz')
    near,ang=orientations(cs,fix)
    data=[dict(frame=f['frame'],frozen_status=f['status'],frozen_reason=f['reason'],n_pos=c['n_pos'],rms_px=c['rms_px'],nearest_other_fixed_frame=fr[k]['frame'],nearest_orientation_deg=t,
               geometry_cost_keep=cc[0],geometry_cost_exchange=cc[1],selection_obs=int(f['n_obs_selection'])) for f,c,k,t,cc in zip(fr,cs,near,ang,a['costs'])]
    metrics=[]
    grid,vec=G.lattice_points(P.G_MAX)
    expected=set(A.key(A.laue_canon(grid[np.linalg.norm(vec,axis=1)>P.G_MIN],'2/m')))
    for name in ('geometry','intensity','ambigator'):
        sw=a[name].astype(bool)
        used,r,q,overlap=inclusion(o,sw)
        if name=='intensity':
            assert np.array_equal(used,fix)
            assert np.allclose(r,[float(f['r_reference_keep']) for f in fr],equal_nan=True)
        for j,row in enumerate(data):
            row.update({name+'_native_exchange':int(sw[j]),name+'_majority_exchange':int(gauge(sw)[j]),name+'_pool_merge':int(used[j]),name+'_rho':r[j],name+'_alternate_rho':q[j],name+'_common_obs':overlap[j],
                        name+'_pool_reason':('accepted' if used[j] else 'insufficient_overlap_or_variation' if not np.isfinite(r[j]) else 'below_significance' if r[j]*np.sqrt(max(row['selection_obs']-1,1))<=norm.isf(P.P_REF) else 'alternative_preferred')})
        for pop,m in [('fixed',fix),('pool',used)]:
            d=out/'tables'/pop/name; d.mkdir(parents=True)
            h,i,s,n=merged(o,gauge(sw),m)
            for convention,H in [('majority',h),('exchanged',A.laue_canon(h@P.OP_SWAP,'2/m'))]:
                path=d/(convention+'.csv')
                table(path,H,i,s,n)
                observed=len(set(A.key(H)) & expected)
                metrics.append(dict(population=pop,method=name,convention=convention,frames=int(m.sum()),selected_obs=int(m[o['fidx']].sum()),retained_obs=int(n.sum()),unique_total=len(H),shell_observed=observed,shell_expected=len(expected),completeness=observed/len(expected),table_sha256=sha(path)))
            if name=='intensity':
                actual={sha(p) for p in d.glob('*.csv')}
                assert actual=={sha(export/k) for k in ('reflections_hkl.csv','reflections_hkl_alternate_ac_exchanged.csv')}
    csvout(out/'frames507.csv',data)
    csvout(out/'excluded232.csv',[d for d,used in zip(data,fix) if not used])
    csvout(out/'merge_metrics.csv',metrics)

if __name__=='__main__': prepare_tables(Path(sys.argv[1]).resolve())
