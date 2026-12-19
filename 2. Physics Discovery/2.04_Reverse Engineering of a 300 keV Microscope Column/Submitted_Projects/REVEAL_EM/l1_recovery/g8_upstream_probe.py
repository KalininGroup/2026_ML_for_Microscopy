"""G8 independent upstream steering + specimen-out beam envelope pilot.
Public model and camera API only. No fit, truth, scoring, or automatic model choice
from hidden values. Freeze candidate conventions and settings before acquisition.
"""
import argparse, hashlib, json, time
from datetime import datetime
from pathlib import Path
import numpy as np
from g4_joint_map_v2 import Joint, LENSES
from emtwin.RaySim import Rays
from g2_image_features import centroid

DEFS=['beam_deflector_upper','beam_deflector_lower']
ANGLES=[0,90,180,270]

def load(p): return json.loads(p.read_text(encoding='utf-8'))
def save(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

class Probe(Joint):
    def context(self,q,ctx):
        self.scope.element('c3_lens').params['peak_field']=self.nom['c3_lens']['peak_field_T_at_1']*ctx['c3']
        self.set_lenses(q[:12],ctx['lens'],ctx['excitation'])
    def beam_sigma(self,q,ctx):
        # Analytic first-order, uniform disk at C2 aperture, independent Gaussian
        # virtual source. No scattering (specimen out), energy spread, clipping
        # downstream or nonlinear corrections in this candidate model.
        self.context(q,ctx)
        src=self.scope.source
        ap=self.scope.element('c2_aperture')
        Ma=self.sim.transfer(src.z,ap.z)['M_kin']
        Mc=self.sim.transfer(src.z,self.zd)['M_kin']
        B=Ma[:2,2:]
        if np.linalg.cond(B)>1e8: raise ValueError('ill-conditioned aperture mapping')
        T=np.linalg.solve(B,np.eye(2))
        X=Mc[:2,:2]-Mc[:2,2:]@T@Ma[:2,:2]
        U=Mc[:2,2:]@T
        sigs=float(src.virtual_source_size)/2.3548
        siga=float(ap.params['diameter'])/4
        C=sigs*sigs*(X@X.T)+siga*siga*(U@U.T)
        return np.sqrt(np.diag(C))*1e3
    def steer(self,q,ctx,name,axis,angle,amp):
        self.context(q,ctx)
        e=self.scope.element(name)
        old=[e.params.get(k,0.) for k in ['field_x','field_y']]
        g=float(self.nom[name]['gain_mT_per_unit'])*1e-3
        t=np.deg2rad(angle+float(self.nom[name]['rotation_deg']))
        u=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])@np.eye(2)[axis]
        xy=[]
        try:
            for sign in [-1,1]:
                e.params['field_x'],e.params['field_y']=map(float,sign*amp*g*u)
                self.sim.refresh()
                rays=Rays(self.scope.source.z,np.zeros((1,4)),np.zeros(1),np.ones(1),np.zeros((1,2)))
                tr=self.sim.trace(rays,planes=[(self.zd,'camera')],apertures=False)
                a,alive=tr.at('camera')
                if not alive[0] or not np.isfinite(a[0,:2]).all(): raise ValueError('invalid central ray')
                xy.append(a[0,:2]*1e3)
        finally:
            e.params['field_x'],e.params['field_y']=old
            self.sim.refresh()
        return (xy[1]-xy[0])/(2*amp)

def moments(image,px):
    a=np.asarray(image,dtype=float); total=float(a.sum())
    if total<=0: return None
    c=centroid(a,px)*1000
    x=(np.arange(a.shape[1])-(a.shape[1]-1)/2)*px*1000
    y=((a.shape[0]-1)/2-np.arange(a.shape[0]))*px*1000
    w=a.sum(0); h=a.sum(1)
    edge=float((a[:8,:].sum()+a[-8:,:].sum()+a[8:-8,:8].sum()+a[8:-8,-8:].sum())/total)
    return dict(centroid_mm=c.tolist(),rms_mm=[float(np.sqrt(((x-c[0])**2)@w/total)),float(np.sqrt(((y-c[1])**2)@h/total))],
                edge_fraction=edge,counts=int(total))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('nominal',type=Path); ap.add_argument('fit',type=Path)
    ap.add_argument('--seed',type=int,default=3)
    ap.add_argument('--expected-start',type=int,default=None)
    ap.add_argument('--execute',action='store_true')
    args=ap.parse_args()
    f=load(args.fit); assert int(f['seed'])==args.seed
    q=np.array(f['fits']['common']['q'] if 'fits' in f else f['q'],float)
    assert q.shape==(18,) and np.isfinite(q).all() and np.max(abs(q))<=2.5
    model=Probe(load(args.nominal))
    contexts=[dict(name='baseline_out',lens=None,excitation=1.,c3=.5,specimen=False,axes=[0,1],baseline_repeats=3)]
    contexts += [dict(name=n,lens=n,excitation=v,c3=.5,specimen=False,axes=[0],baseline_repeats=1)
                 for n,v in zip(LENSES,[1.04,.96,.96,.96])]
    contexts += [dict(name='condenser_'+str(c),lens=None,excitation=1.,c3=c,specimen=False,axes=[0],baseline_repeats=1) for c in [.4,.6]]
    contexts += [dict(name='baseline_in',lens=None,excitation=1.,c3=.5,specimen=True,axes=[0,1],baseline_repeats=1)]
    planned=[]
    for ctx in contexts:
        item=dict(**ctx,pairs=[])
        if not ctx['specimen']: item['predicted_rms_mm']=model.beam_sigma(q,ctx).tolist()
        for name in DEFS:
            for axis in ctx['axes']:
                raw=[model.steer(q,ctx,name,axis,a,.01) for a in ANGLES]
                largest=max(float(np.linalg.norm(v)) for v in raw)
                # Aim for 0.3 mm peak displacement, never exceed 0.5 command.
                amp=float(np.clip(.3/max(largest,1e-12),.001,.5))
                pred={str(a):model.steer(q,ctx,name,axis,a,amp).tolist() for a in ANGLES}
                if max(np.linalg.norm(v)*amp for v in pred.values())>3:
                    raise ValueError('predicted steering displacement exceeds screen')
                item['pairs'].append(dict(deflector=name,axis=axis,amplitude=amp,predicted_mm_per_unit=pred))
        planned.append(item)
    n=sum(c['baseline_repeats']+2*len(c['pairs']) for c in planned)
    assert n==50
    out=Path.home()/'REVEAL-EM-results'/datetime.now().strftime('G8_upstream_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    plan=out/'frozen_plan.json'
    save(plan,dict(seed=args.seed,source_fit_sha256=sha(args.fit),source_nominal_sha256=sha(args.nominal),
                   q=q.tolist(),contexts=planned,planned_images=n,
                   limitations='Central-ray steering and first-order beam envelope candidates; four command conventions predeclared. No verified mapping or clipping model.'))
    digest=sha(plan)
    print('FROZEN PLAN',plan,digest,'images',n,flush=True)
    for ctx in planned:
        print('PLAN',json.dumps(ctx,separators=(',',':')),flush=True)
    if not args.execute: return
    from mlm3.column_oracle.client import ColumnClient
    col=ColumnClient(host='127.0.0.1',port=8790)
    info=col.info(); start=int(info['acquisitions'])
    assert info['level']=='L1' and int(info['seed'])==args.seed and start+n<=int(info['budget'])
    if args.expected_start is not None: assert start==args.expected_start
    idx=0; records=[]
    def shot(ctx,deflector=None,axis=0,command=0.):
        nonlocal idx
        col.reset()
        col.set_lens('c3_lens',ctx['c3'])
        if ctx['lens']: col.set_lens(ctx['lens'],ctx['excitation'])
        col.set_specimen(ctx['specimen'])
        if deflector:
            u=np.eye(2)[axis]*command
            col.set_deflector(deflector,float(u[0]),float(u[1]))
        data=col.acquire(exposure_s=.01,binning=2)
        image=data.pop('image'); idx+=1; state=col.state()
        path=out/f'{idx:03d}.npz'; np.savez_compressed(path,image=image)
        r=dict(index=idx,context=ctx['name'],deflector=deflector,axis=axis,command=command,
               state=state,metadata=data,image=path.name,sha256=sha(path))
        with (out/'observations.jsonl').open('a',encoding='utf-8') as log: log.write(json.dumps(r)+'\n')
        assert state['acquisitions']==start+idx and image.shape==(2048,2048) and image.dtype==np.uint32
        px=float(data['pixel_size_m']); r['moments']=moments(image,px)
        with (out/'features.jsonl').open('a',encoding='utf-8') as log: log.write(json.dumps(r)+'\n')
        print('SHOT',idx,'/',n,ctx['name'],deflector,command,'moments',r['moments'],flush=True)
        return r['moments']
    def valid(m): return m is not None and m['edge_fraction']<.001
    try:
        for ctx in planned:
            base=[shot(ctx) for _ in range(ctx['baseline_repeats'])]
            rec=dict(context=ctx['name'],specimen=ctx['specimen'],baselines=base,pairs=[])
            good=[m for m in base if valid(m)]
            if good and not ctx['specimen']:
                obs=np.mean([m['rms_mm'] for m in good],axis=0)
                pred=np.array(ctx['predicted_rms_mm'])
                rec['envelope']=dict(measured_mm=obs.tolist(),predicted_mm=pred.tolist(),relative_error=(pred/obs-1).tolist())
            for p in ctx['pairs']:
                a=p['amplitude']; minus=shot(ctx,p['deflector'],p['axis'],-a); plus=shot(ctx,p['deflector'],p['axis'],a)
                item=dict(**p,valid=valid(minus) and valid(plus))
                if item['valid']:
                    obs=(np.array(plus['centroid_mm'])-minus['centroid_mm'])/(2*a)
                    item['measured_mm_per_unit']=obs.tolist()
                    item['absolute_displacement_error_mm']={key:(np.array(v)*2*a-obs*2*a).tolist() for key,v in p['predicted_mm_per_unit'].items()}
                    if good:
                        mid=(np.array(plus['centroid_mm'])+minus['centroid_mm'])/2
                        item['midpoint_error_mm']=(mid-np.mean([m['centroid_mm'] for m in good],axis=0)).tolist()
                    item['pair_count_ratio']=min(minus['counts'],plus['counts'])/max(minus['counts'],plus['counts'])
                rec['pairs'].append(item)
            records.append(rec); save(out/'results.json',records)
    finally:
        col.reset(); final=col.state(); save(out/'final_state.json',final)
    assert idx==n and final['acquisitions']==start+n and sha(plan)==digest
    rms=lambda v:float(np.sqrt(np.mean(np.sum(np.square(v),axis=1)))) if len(v) else None
    conventions={}
    for name in DEFS:
        train=[p for r in records if r['context']=='baseline_out' for p in r['pairs'] if p['deflector']==name and p['valid']]
        test=[p for r in records if r['context'] not in ('baseline_out','baseline_in') for p in r['pairs'] if p['deflector']==name and p['valid']]
        if not train:
            conventions[name]=dict(status='no valid baseline pairs'); continue
        errors={str(a):rms([p['absolute_displacement_error_mm'][str(a)] for p in train]) for a in ANGLES}
        choice=min(errors,key=errors.get)
        conventions[name]=dict(baseline_errors_mm=errors,selected_candidate_deg=int(choice),baseline_pairs=len(train),
            other_out_pairs=len(test),other_out_displacement_RMSE_mm=rms([p['absolute_displacement_error_mm'][choice] for p in test]))
    env=[r['envelope']['relative_error'] for r in records if 'envelope' in r]
    report=dict(seed=args.seed,start_count=start,end_count=final['acquisitions'],remaining=int(info['budget'])-final['acquisitions'],
        frozen_plan_sha256=digest,valid_pairs=sum(p['valid'] for r in records for p in r['pairs']),
        total_pairs=sum(len(r['pairs']) for r in records),conventions=conventions,
        valid_envelopes=len(env),envelope_relative_component_RMSE=float(np.sqrt(np.mean(np.square(env)))) if env else None,
        note='Baseline-only selection among predeclared steering conventions. Other specimen-out contexts are prospective checks; no physical refit. Envelope model and convention not independently calibrated.')
    save(out/'summary.json',report); print('G8_SUMMARY',json.dumps(report,separators=(',',':')),flush=True); print('SAVED:',out)
if __name__=='__main__':main()
