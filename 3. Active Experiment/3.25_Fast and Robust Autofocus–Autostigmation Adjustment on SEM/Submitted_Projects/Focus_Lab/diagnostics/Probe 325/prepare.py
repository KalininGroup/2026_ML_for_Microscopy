"""Input preparation only. No regressor, outcome or movement is evaluated."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paths325 import *
from concurrent.futures import ProcessPoolExecutor,as_completed
import traceback
import scipy.optimize
class RestrictedGrid(synth.GridImages):
    """The renderer has no permission to read an outer-shell pixel."""
    def image(self,d):
        key=tuple(int(i) for i in d)
        assert not self.on_outer_layer(key) and self.inside(key),key
        ans=super().image(key)
        assert hashed(ans)==self.expected[key]
        self.used.add(key)
        return ans

def prepare(v):
    dest=inputs/v
    dest.mkdir(exist_ok=True)
    if (dest/'audit.json').is_file():return 'already prepared'
    def say(t):
        with (dest/'prep.log').open('a')as f:print(stamp(),t,file=f)
    h=width(v)//2
    ro=RestrictedGrid(raw,v,cache_size=16)
    with np.load(ctrl/'features'/(v+'.npz'),allow_pickle=False)as data:
        ro.expected={tuple(q):k.decode() for q,k in zip(data['xyz'],data['keys'])}
    ro.used=set()
    assert len(ro.expected)==(2*h+1)**3 and set(ro.expected)==set(ro.offsets())
    allowed={q for q in ro.offsets() if max(map(abs,q))<h}
    expected=(width(v)-2)**3
    assert len(allowed)==expected
    log=[]
    orig=scipy.optimize.minimize
    def record(*args,**kwargs):
        sol=orig(*args,**kwargs)
        log.append(dict(success=bool(sol.success),status=int(sol.status),message=str(sol.message),iterations=int(sol.nit),evaluations=int(sol.nfev)))
        return sol
    scipy.optimize.minimize=record
    try:
        fit=synth.fit_grid(ro,exclude_outer=True,progress=say)
    finally:
        scipy.optimize.minimize=orig
    assert len(log)==1 and ro.used==allowed and fit.exclude_outer and fit.n_images==expected-1
    assert np.isfinite([*fit.theta,fit.noise,fit.nll,fit.nll_no_blur]).all() and fit.noise>0
    fit.to_npz(dest/'inner.npz')
    # Both slots deliberately point to the inner-only fit.
    gen=synth.GridSynth(ro,fit,fit_inner=fit)
    rows=[];images=[];keylist=[];starts=start_list(v)
    for i,q in enumerate(starts):
        z,x,y=q
        target=(int(np.sign(z))*h,x,y)
        assert synth.inner_neighbour(ro,target)==q
        assert target not in ro.used
        for draw in draws:
            pic,info=gen.heldout_frame(target,draw=draw)
            assert tuple(info["source"])==q and not info['real'] and info['steps_outside']==1
            assert pic.dtype==np.uint8 and pic.shape==(388,388)
            if i in (0,len(starts)-1):
                rep,_=gen.heldout_frame(target,draw=draw)
                assert np.array_equal(rep,pic)
            key=hashed(pic)
            rows.append(dict(volume=v,date=day[v],index=i,z=z,x=x,y=y,outward_z=target[0],draw=draw,
                        seed=synth._seed(v,target,q,draw,fit.exclude_outer),start_sha=ro.expected[q],
                        real_sha=ro.expected[target],sim_sha=key,
                        blur_min_px=min(info['added_blur_sd_px']),blur_max_px=max(info['added_blur_sd_px'])))
            keylist.append(key)
            images.append(image_features(pic))
    assert ro.used==allowed
    # In a different object, read the unmodified frames and check the full archived image+feature set.
    real=synth.GridImages(raw,v,cache_size=2)
    index=[]
    with np.load(ctrl/'features'/(v+'.npz'),allow_pickle=False)as f:
        for a,k,feat in zip(f['xyz'],f['keys'],f['x']):
            q=tuple(map(int,a));p=real.image(q)
            assert hashed(p)==k.decode() and np.array_equal(image_features(p),feat)
            index.append(dict(z=q[0],x=q[1],y=q[2],role='reference' if not any(q) else 'fit' if q in allowed else 'excluded',sha256=k.decode()))
    X=np.stack(images).reshape(len(starts),len(draws),16)
    assert np.isfinite(X).all()
    np.savez_compressed(dest/'probes.npz',features=X,starts=starts,draws=draws,sha256=np.array(keylist,dtype='S64').reshape(len(starts),len(draws)))
    csvout(dest/'recorded.csv',index)
    csvout(dest/'rendered.csv',rows)
    rec=dict(volume=v,date=day[v],width=width(v),starts=len(starts),draws=list(draws),
             expected_images=expected-1,fit_n=fit.n_images,calibration_pixels_from=len(ro.used),
             withheld=width(v)**3-expected,outer_read_count=len(ro.used-allowed),
             exclude_outer=fit.exclude_outer,theta=fit.theta.tolist(),handedness=int(fit.h),noise=fit.noise,
             nll=fit.nll,nll_no_blur=fit.nll_no_blur,optimizer=log[0],source_hash=sha(source/'sem_fastgym/oob_synth.py'),
             input_hashes={n:sha(dest/n) for n in ('recorded.csv','rendered.csv','inner.npz','probes.npz')})
    jwrite(dest/'audit.json',rec)
    say('input checks complete')
    return 'prepared'
if __name__=='__main__':
    assert not (wd/'protocol.lock.json').exists()
    inputs.mkdir(exist_ok=True)
    order=sorted(views,key=lambda v:(-width(v),v))
    order.insert(1,order.pop(order.index('vol_01')))
    order.insert(3,order.pop(order.index('vol_09')))
    failed=[]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('RENDER_WORKERS','4')))as pool:
        fs={pool.submit(prepare,v):v for v in order}
        for f in as_completed(fs):
            v=fs[f]
            try:print(stamp(),v,f.result(),flush=True)
            except Exception:
                failed.append(v);traceback.print_exc()
    assert not failed,failed
    print(stamp(),'All volumes prepared. No controller used.',flush=True)

