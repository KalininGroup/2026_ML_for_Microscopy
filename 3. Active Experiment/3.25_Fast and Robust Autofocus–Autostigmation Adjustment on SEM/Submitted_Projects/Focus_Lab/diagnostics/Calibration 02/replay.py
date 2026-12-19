"""Re-render the paired probes, then rerun both complete movement schedules."""
import sys,json,statistics,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from refit import *
from run_pairs import arrays,Swap,call,fast,SCHEDULES,command,exact,vec,COLS
from learn import train,partitions,pair
from summarize import rule,tab
from statistics import fmean as mean
starts=start_list(V)
summary=csvin(results/'volume.csv')
def recalc(k,change=None,exclude=False):
    rows=[r for r in summary if r['pair']=='draw'+str(k)]
    assert len(rows)==40 and {r['volume']for r in rows}==set(views)
    d={}
    for t in days:
        vs={r['volume']:float(r['delta'])for r in rows if r['date']==t}
        if t==day[V]:
            assert len(vs)==7 and V in vs
            if exclude:del vs[V]
            elif change is not None:vs[V]=change
        d[t]=mean(vs.values())
    return dict(**rule([dict(delta=x) for x in d.values()]),dates=d,
        leave={t:mean(x for u,x in d.items()if u!=t)for t in days})
def main():
    report=json.loads((here/'fits.json').read_text())
    assert report['passed'] and report['protocol']==sha(here/'Protocol.md') and report['refit']==sha(here/'refit.py')
    assert report['files_verified']==check_parent()
    trainset,held=partitions()['day'+day[V]]
    assert len(trainset)==33 and V in held and all(day[u]!=day[V] for u in trainset)
    model=train(trainset);model.n_jobs=1
    score,jumps,hashes,gridX=arrays(V,model)
    print('training split verified',len(trainset),len(held),flush=True)
    old_first={(int(r['index']),int(r['draw'])):r for r in tab(results/(V+'-first.csv.gz'))}
    old_final={(int(r['index']),int(r['draw']),r['arm']):r for r in tab(results/(V+'-episodes.csv.gz'))}
    old_render={(int(r['index']),int(r['draw'])):r for r in csvin(src/'rendered.csv')}
    assert len(old_first)==300 and len(old_final)==600 and len(old_render)==250
    g=grid()
    gens={}
    for n,r in report['fits'].items():
        p=src/'inner.npz' if n=='original' else here/(n+'.npz')
        if n!='original':assert sha(p)==r['sha256']
        fit=synth.GridFit.from_npz(p)
        assert fit.exclude_outer and fit.h==-1
        gens[n]=synth.GridSynth(g,fit,fit)
    with np.load(src/'probes.npz',allow_pickle=False)as a: baseline=a['features']
    allrows=[];descriptors=[]; imgsz=388*388
    for i,q in enumerate(starts):
        z,x,y=q
        target=(3 if z>0 else -3,x,y)
        partner=image_features(g.image((z-int(np.sign(z)),x,y)))
        for k in draws:
            seed=synth._seed(V,target,q,k,True)
            assert seed==int(old_render[i,k]['seed'])
            for n,gen in gens.items():
                pic,info=gen.heldout_frame(target,draw=k)
                assert tuple(info['source'])==q and not info['real'] and pic.size==imgsz
                feat=image_features(pic)
                if n=='original':
                    assert hashed(pic)==old_render[i,k]['sim_sha'] and np.array_equal(feat,baseline[i,k])
                    ref=pic
                diff=np.abs(pic.astype(np.int16)-ref)
                allrows.append(dict(fit=n,index=i,start=q,draw=k,seed=seed,hash=hashed(pic),changed_pixels=int(np.count_nonzero(diff)),
                    total_intensity_diff=int(diff.sum()),max_intensity_diff=int(diff.max())))
                descriptors.append(pair(partner,feat) if z>0 else pair(feat,partner))
    assert len(allrows)==1250
    preds=model.predict(np.stack(descriptors))
    assert np.isfinite(preds).all()
    for r,pred,jump in zip(allrows,preds,command(preds)):
        n,i,q,k=r['fit'],r['index'],r['start'],r['draw']
        j=vec(jump);prev=old_first[i,k];real=old_first[i,-1]
        old=tuple(int(prev['j'+a]) for a in 'zxy')
        assert vec(jumps[q])==tuple(int(real['j'+a])for a in 'zxy')
        err=sum(abs(a+b)for a,b in zip(q,j))
        r.update(pred=pred.tolist(),jump=j,archived_jump=old,move_changed=int(j!=old),error=err,recorded_error=int(real['error']),
            original_error=int(prev['error']),error_changed=int(err!=int(prev['error'])))
        for name,steps in SCHEDULES.items():
            ep=Swap(q,3,25,score,jumps,replacement=j)
            out=call(ep,fast,'learn',steps)
            assert ep.commands[0]==j and out[3]==out[4] and out[3]<=25
            prior=old_final[i,k,name]
            path=json.dumps(ep.path,separators=(',',':'))
            same=path==prior['moves_path']
            if j==old:
                assert same and all(str(b)==prior[a]for a,b in zip(COLS,out)) and exact(out)==int(prior['hit'])
            else:assert not same
            r.update({name+'_path':path,name+'_path_changed':int(not same),name+'_stop':out[5],name+'_hit':exact(out),
                name+'_hit_changed':int(exact(out)!=int(prior['hit'])),name+'_cost':out[3],name+'_old_hit':int(prior['hit'])})
        if n=='original':assert not r['move_changed'] and not r['error_changed']
    csvout(here/'actions.csv',allrows)
    rows=[]
    for n,k in itertools.product(gens,draws):
        group=[r for r in allrows if r['fit']==n and r['draw']==k]
        assert len(group)==50
        total=lambda a:sum(r[a]for r in group)
        vol=mean(r['error']-r['recorded_error']for r in group)
        if n=='original':assert abs(vol-next(float(x['delta'])for x in summary if x['pair']==f'draw{k}' and x['volume']==V))<1e-12
        val=recalc(k,vol)
        rows.append(dict(fit=n,draw=k,different_frames=sum(r['changed_pixels']>0 for r in group),
            changed_fraction=total('changed_pixels')/(50*imgsz),mean_abs_intensity=total('total_intensity_diff')/(50*imgsz),
            max_intensity=max(r['max_intensity_diff']for r in group),moves=total('move_changed'),errors=total('error_changed'),
            unit_paths=total('multiH_path_changed'),unit_hits_changed=total('multiH_hit_changed'),unit_hits=total('multiH_hit'),
            coarse_paths=total('hybrid_path_changed'),coarse_hits_changed=total('hybrid_hit_changed'),coarse_hits=total('hybrid_hit'),
            volume_delta=vol,**{k:v for k,v in val.items()if k not in ('dates','leave')}))
    csvout(here/'draws.csv',rows)
    original=json.loads((results/'decision.json').read_text())
    unchanged=recalc(0);exclude=recalc(0,exclude=True)
    assert abs(unchanged['date_delta']-original['date_delta'])<1e-12 and abs(exclude['date_delta']-original['fit_sensitivity']['delta'])<1e-12
    # Enumerate every integer command in the original clip box for each start.
    lo=[];hi=[]
    for i,q in enumerate(starts):
        possible=[sum(abs(a+b)for a,b in zip(q,j)) for j in itertools.product(range(-3,4),repeat=3)]
        assert min(possible)==0 and max(possible)==sum(map(abs,q))+9
        recorded=int(old_first[i,-1]['error'])
        lo.append(min(possible)-recorded);hi.append(max(possible)-recorded)
    mainfit=next(r for r in rows if r['fit']=='full' and r['draw']==0)
    d=dict(stamp=stamp(),code=sha(__file__),fits=sha(here/'fits.json'),training=trainset,held=held,
        verified_original_frames=250,verified_original_paths=500,compared_paths=2000,
        original=unchanged,excluded=exclude,refit=recalc(0,mainfit['volume_delta']),primary=mainfit,
        bounds=dict(min_volume=mean(lo),max_volume=mean(hi),min=recalc(0,mean(lo)),max=recalc(0,mean(hi))),
        verified_original_files=check_parent())
    jwrite(here/'check.json',d)
    print(mainfit,flush=True)
if __name__=='__main__':main()
