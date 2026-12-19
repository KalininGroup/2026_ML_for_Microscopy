"""Transfer across survey and zoom. This program never uses angle metadata."""
from geometry import *
from profile import fit,readout,fit_maps_multi
from angle_evidence import catalogue
from itertools import chain
import argparse

def independent(h,W,lib,T,F,winners,devices):
    ids=sorted(set(z['material'] for z in chain.from_iterable(winners)))
    test=fit_maps_multi(lib,h.S,h.X[None],W,devices=devices,dtype=np.float64,topk=1,items=ids)
    gap=float(np.max(abs(test['tk_tot'][:,:,0,0]-F['loss'][0,ids])))
    assert gap<1.e-8
    correct=0;worst=0.
    for per in winners:
        for i,z in enumerate(per):
            q=ids.index(z['material'])
            d=abs(test['tk_col'][q,i,0,0,h.evaluation[i]].astype('d').mean()-z['test'])
            worst=max(worst,float(d))
            if np.array_equal(test['tk_cfg'][q,i,0,0],z['config']):correct+=1
    assert worst<2.e-6
    return dict(models=ids,max_train_gap=gap,config_matches=correct,config_checks=len(winners)*len(W),max_test_gap=worst)

def predict_data(h,a,devices,lib,sets):
    import cupy as cp
    T=h.transform(h.X[None])
    src=[('partner',h.A),('other',load_panel(KEYS[1-KEYS.index(h.key)],PAIRS[KEYS[1-KEYS.index(h.key)]][0])),
         ('AB',load_panel('wong2020','fig3a')),('reversed',h.A)]
    groups=[('original','physics'),('union','expanded')]
    out=a.out/h.key
    out.mkdir(exist_ok=True,parents=True)
    for gap in (.10,0.,.20):
        target=out/('real_%02d.json'%round(100*gap))
        if target.is_file():continue
        start=time.monotonic()
        W=h.masks(gap)
        pred=within(h,T,W)
        info=dict(geometry=h.describe(W),buffer=gap,team={},columns={})
        for i,(tag,s) in enumerate(src):
            A=Alignment(h,s)
            obs=s['didv'][None]
            if tag=='reversed':obs=obs[:,:,::-1].copy()
            with cp.cuda.Device(devices[i%len(devices)]):
                pool=cp.get_default_memory_pool()
                pool.set_limit(size=1000*2**20)
                X,X0,idx,d=A.fit(obs,T,W,cp,True)
                pool.free_all_blocks()
            pred[tag]=X;pred[tag+'_identity']=X0
            info['team'][tag]=dict(source=s['key'],codes=idx[0].tolist(),
                     values=[A.decode(c) for c in idx[0]],candidate_count=A.count,max_error=d)
        pred['fusion']=unit(pred['partner']+pred['interpolation'])
        sub=(nominal_nu(h.A)>=h.nu.min())&(nominal_nu(h.A)<=h.nu.max())
        av=np.tile(h.A['didv'][:,sub].mean(1,keepdims=True),(1,len(h.gate)))
        ref=np.interp(h.bias,h.A['bias'],av[:,0])
        pred['partner_mean']=h.transform(np.broadcast_to(ref[None,:,None],(1,len(ref),len(h.gate))))
        F,stamp=fit(h,lib,T,W,devices)
        records={};info['pool']=stamp
        for key,tag in groups:
            ids=[lib.names.index(name) for name in sets[key]]
            estimate,rows=readout(h,T,W,lib,F,items=ids)
            pred[tag]=estimate;records[tag]=rows[0]
        info['verification']=independent(h,W,lib,T,F,records.values(),devices)
        info['selection']=records
        info['time']=time.monotonic()-start
        info['summary']=summarize(h,T,pred)
        for tag,z in pred.items():
            val=loss(z,T)[0]
            info['columns'][tag]=val.tolist()
            assert np.isfinite(val).all() and len(val)==len(h.nu)
        save(target,info)
        print(h.key,gap,'validation',info['verification'],'elapsed',round(info['time'],2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('mesh','boundary','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--devices',default='0,1,2,3')
    a=p.parse_args()
    devices=list(map(int,a.devices.split(',')))
    lib,sets,_,_=catalogue(a)
    assert len(sets['original'])==86 and len(sets['union'])==216
    for key in KEYS:predict_data(Field(key),a,devices,lib,sets)
