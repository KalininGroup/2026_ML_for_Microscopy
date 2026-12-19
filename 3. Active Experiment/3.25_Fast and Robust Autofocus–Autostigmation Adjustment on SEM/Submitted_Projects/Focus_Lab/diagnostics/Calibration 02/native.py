"""Cross-check every original and double precision trajectory on the upstream simulator."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from refit import *
from run_pairs import NativeSwap, SEMSimulator, SCHEDULES, call, fast, exact, vec, Fast, train, partitions, pair, command
def main():
    report=json.loads((here/'check.json').read_text())
    assert sha(here/'fits.json')==report['fits'] and sha(here/'replay.py')==report['code']
    a,b=partitions()['day'+day[V]]
    assert a==report['training'] and b==report['held']
    clf=train(a);clf.n_jobs=1
    fast_model=Fast(clf)
    with np.load(cache/(V+'.npz'),allow_pickle=False) as dat:hashes=dat['hashes']
    g=grid()
    gens={}
    for n,p in [('original',src/'inner.npz'),('full',here/'full.npz')]:
        fit=synth.GridFit.from_npz(p)
        gens[n]=synth.GridSynth(g,fit,fit)
    sim=SEMSimulator(raw,volume_id=V,max_steps=25,open_world_margin=2)
    starts=start_list(V)
    output=[]
    for r in csvin(here/'actions.csv'):
        n=r['fit']
        if n not in gens:continue
        i=int(r['index']);k=int(r['draw'])
        q=starts[i]
        z,x,y=q
        pic,info=gens[n].heldout_frame((3 if z>0 else -3,x,y),draw=k)
        assert hashed(pic)==r['hash'] and tuple(info['source'])==q
        ft=image_features(pic)
        for arm,steps in SCHEDULES.items():
            ep=NativeSwap(sim,V,q,3,'multi',fast_model,hashes,feature=ft)
            out=call(ep,fast,'learn',steps)
            end=sim.stop()
            assert [list(x)for x in ep.path]==json.loads(r[arm+'_path']) and out[5]==r[arm+'_stop']
            assert list(end.final_offset)==out[:3] and end.steps==out[3]==int(r[arm+'_cost'])
            assert int(end.success)==exact(out)==int(r[arm+'_hit'])
            assert str(ep.commands[0])==r['jump']
            output.append(dict(index=i,draw=k,arm=arm,fit=n,first=ep.commands[0],end=out[:3],status=end.outcome,
                               images=out[3],hit=exact(out)))
        if len(output)%200==0:print(len(output),'verified',flush=True)
    assert len(output)==len({(r['index'],r['draw'],r['arm'],r['fit'])for r in output})==1000
    csvout(here/'native.csv',output)
    jwrite(here/'verified.json',dict(at=stamp(),original_manifest_count=check_parent(),n=len(output),
        hashes={p.name:sha(p)for p in sorted(here.iterdir())if p.name!='verified.json' and p.suffix in ('.csv','.py','.npz','.json')}))
if __name__=='__main__':main()
