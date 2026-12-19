"""G4 revised joint 18-parameter MAP (quarter-turn convention hypothesis) using public ray tracing + measured images.
Offline inference only, no oracle calls, no truth. Uses existing g3_lens_map.Model.
"""
import argparse, json, time
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from g3_lens_map import Model, LENSES, PARAMS, angle_diff
from emtwin.RaySim import Rays

DEFS=['upper','lower']
DP=['gain_mT_per_unit','rotation_deg','z_mm']
SIG_M=.015; SIG_ANGLE=.25; SIG_R=.005
STEP=.003

class Joint(Model):
    def __init__(self,nom):
        super().__init__(nom)
        self.dmu=np.array([[nom['image_deflector_'+s][p] for p in DP] for s in DEFS]).ravel()
        self.dsd=np.array([[.1*self.dmu[3*i],5.,2.] for i in range(2)]).ravel()
    def response(self,q,row):
        self.set_lenses(q[:12],row.get('lens'),float(row.get('excitation',1.)))
        short=row['deflector']; axis=int(row.get('axis',0))
        i=DEFS.index(short); gain,angle,z=(self.dmu+self.dsd*q[12:]).reshape(2,3)[i]
        e=self.scope.element('image_deflector_'+short)
        e.z=z*1e-3; e.center[2]=e.z
        a=np.deg2rad(angle+90.0); R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        # Candidate command-to-field convention: fixed +90 degrees, then positive physical rotation.
        # The fixed offset is inferred from development residuals, not an independently confirmed API convention.
        u=np.eye(2)[axis]; pos=[]
        try:
            for sign in [-1,1]:
                field=R@u*(sign*.5*gain*1e-3)
                e.params['field_x'],e.params['field_y']=map(float,field)
                self.sim.refresh()
                rays=Rays(self.zs,np.zeros((1,4)),np.zeros(1),np.ones(1),np.zeros((1,2)))
                tr=self.sim.trace(rays,planes=[(self.zd,'camera')],apertures=False)
                xy,alive=tr.at('camera')
                if not alive[0] or not np.isfinite(xy[0,:2]).all():
                    raise ValueError('Invalid public central ray')
                pos.append(xy[0,:2]*1e3)
            return pos[1]-pos[0]
        finally:
            e.params['field_x']=e.params['field_y']=0.
            self.sim.refresh()

def lens_res(model,q,rows):
    r=[]
    for row in rows:
        m,a=model.predict(q[:12],row,'correlated')
        r.extend([np.log(m/row['magnification'])/SIG_M,angle_diff(a,row['rotation_mod90_deg'])/SIG_ANGLE])
    return np.asarray(r)

def response_res(model,q,rows):
    return np.concatenate([(model.response(q,row)-row['response_mm_per_command'])/SIG_R for row in rows])

def lens_metrics(model,q,rows):
    m=[]; a=[]
    for row in rows:
        pred,rot=model.predict(q[:12],row,'correlated')
        m.append(pred/row['magnification']-1); a.append(angle_diff(rot,row['rotation_mod90_deg']))
    return dict(relative_M_RMSE=float(np.sqrt(np.mean(np.square(m)))),angle_RMSE_deg=float(np.sqrt(np.mean(np.square(a)))))

def response_metrics(model,q,rows):
    rr=[]
    for row in rows:
        obs=np.array(row['response_mm_per_command']); pred=model.response(q,row)
        rr.append(dict(lens=row.get('lens'),excitation=row.get('excitation',1.),deflector=row['deflector'],axis=row.get('axis',0),
                       measured=obs.tolist(),predicted=pred.tolist(),error=(pred-obs).tolist()))
    return dict(vector_RMSE_mm_per_command=float(np.sqrt(np.mean([np.sum(np.square(r['error'])) for r in rr]))),
                component_RMSE_mm_per_command=float(np.sqrt(np.mean([np.square(r['error']) for r in rr]))),details=rr)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('lens_run',type=Path); ap.add_argument('repeat_run',type=Path)
    ap.add_argument('global_fit',type=Path); ap.add_argument('mixed_run',type=Path)
    ap.add_argument('--max-nfev',type=int,default=80); args=ap.parse_args()
    nom=json.loads((args.lens_run/'public_nominal.json').read_text(encoding='utf-8'))
    lens=[json.loads(l) for l in (args.lens_run/'features.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    lens=[r for r in lens if r.get('peak_to_median_power',0)>=1000 and r.get('crop_fraction',0)>=.99 and 0<r.get('magnification',0)<=256*28e-6/(4*463e-9)]
    train=[r for r in lens if abs(r['excitation']-.97)>1e-8]
    lenshold=[r for r in lens if abs(r['excitation']-.97)<=1e-8]
    assert len(lenshold)>0 and any(r['lens'] is None for r in train) and all(sum(r['lens']==n for r in train)>=2 for n in LENSES)
    base=json.loads((args.repeat_run/'summary.json').read_text(encoding='utf-8'))['centroid_response_mm_per_command']
    baseline=[dict(lens=None,excitation=1.,deflector=s,axis=axis,response_mm_per_command=np.asarray(base[s])[:,axis].tolist()) for s in DEFS for axis in [0,1]]
    mix=json.loads((args.mixed_run/'summary.json').read_text(encoding='utf-8'))
    assert mix['end_count']-mix['start_count']==48
    mtrain=baseline+[r for r in mix['response'] if r['split']=='train' and r['valid']]
    mhold=[r for r in mix['response'] if r['split']=='holdout' and r['valid']]
    assert len(mtrain)==20 and len(mhold)==8, 'Inspect invalid pairs before fitting'
    prior=json.loads(args.global_fit.read_text(encoding='utf-8'))['selected_by_training_cost']
    q0=np.r_[prior['q'],np.zeros(6)]; assert len(q0)==18
    model=Joint(nom)
    # Conditional starting guesses from baseline response orientation/amplitude.
    for i,s in enumerate(DEFS):
        row=next(r for r in baseline if r['deflector']==s and r['axis']==0)
        p=model.response(q0,row); y=np.array(row['response_mm_per_command'])
        if np.linalg.norm(p)>1e-9:
            q0[12+3*i]=np.clip((np.linalg.norm(y)/np.linalg.norm(p)-1)/.1,-2.4,2.4)
            angle=np.degrees(np.arctan2(y[1],y[0])-np.arctan2(p[1],p[0]))
            q0[13+3*i]=np.clip(((angle+180)%360-180)/5,-2.4,2.4)
    q0=np.clip(q0,-2.5+1e-8,2.5-1e-8)
    print('INITIAL DEFLECTOR q:',q0[12:].tolist(),flush=True)
    # Fit deflectors first, preserving the successful G3 lens fit.
    fixed_lenses=q0[:12].copy()
    def conditional(d):
        return np.r_[response_res(model,np.r_[fixed_lenses,d],mtrain),d]
    stage=least_squares(conditional,q0[12:],bounds=(-2.5,2.5),diff_step=.003,max_nfev=60)
    q0[12:]=stage.x
    print('CONDITIONAL DEFLECTOR FIT:',json.dumps(dict(cost=float(stage.cost),q=stage.x.tolist(),success=bool(stage.success))),flush=True)
    out=Path.home()/'REVEAL-EM-results'/datetime.now().strftime('G4_joint_v2_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False); print('SAVING:',out,flush=True)
    calls=0; t=time.perf_counter()
    def data(q):
        return np.r_[lens_res(model,q,train),response_res(model,q,mtrain)]
    def objective(q):
        nonlocal calls
        r=data(q); calls+=1
        if calls%30==1: print('evaluation',calls,'data_RMS',float(np.sqrt(np.mean(r*r))),flush=True)
        return np.r_[r,q]
    def jac(q):
        b=objective(q); J=np.empty((len(b),18))
        for i in range(18):
            qq=q.copy(); step=STEP if q[i]+STEP<=2.5 else -STEP
            qq[i]+=step; J[:,i]=(objective(qq)-b)/step
        return J
    pre=np.r_[prior['q'],np.zeros(6)]
    before=dict(lens_holdout=lens_metrics(model,pre,lenshold),mixed_holdout=response_metrics(model,pre,mhold))
    fit=least_squares(objective,q0,jac=jac,bounds=(-2.5,2.5),max_nfev=args.max_nfev,ftol=1e-7,xtol=1e-7,gtol=1e-7)
    q=fit.x; J=fit.jac[:-18]; sv=np.linalg.svd(J,compute_uv=False)
    cov=np.linalg.solve(np.eye(18)+J.T@J,np.eye(18))
    mu=np.r_[model.mu,model.dmu]; sd=np.r_[model.sd,model.dsd]
    theta=mu+sd*q; local=sd*np.sqrt(np.maximum(np.diag(cov),0))
    names=[(n,p) for n in LENSES for p in PARAMS]+[('image_deflector_'+s,p) for s in DEFS for p in DP]
    estimates={}
    for i,(n,p) in enumerate(names):
        estimates.setdefault(n,{})[p]={'estimate':float(theta[i]),'local_sd':float(local[i]),'prior_sd':float(sd[i])}
    result=dict(seed=int(__import__('os').environ['REVEAL_SEED']),success=bool(fit.success),termination=fit.message,seconds=time.perf_counter()-t,
        acquisitions_at_mixed_end=mix['end_count'],new_acquisitions=0,cost=float(fit.cost),q=q.tolist(),
        command_to_field_offset_deg=90.0,conditional_deflector_fit=dict(cost=float(stage.cost),q=stage.x.tolist(),success=bool(stage.success)),
        estimates=estimates,boundary_parameters=[f'{n}.{p}' for i,(n,p) in enumerate(names) if abs(q[i])>2.49],
        data_singular_values=sv.tolist(),before=before,
        lens_train=lens_metrics(model,q,train),lens_holdout=lens_metrics(model,q,lenshold),
        mixed_train=response_metrics(model,q,mtrain),mixed_holdout=response_metrics(model,q,mhold),
        limitations='Development seed only. Approximate central-ray and correlated observation models; candidate fixed +90 degree command-to-field offset inferred from inspected development residuals; physical rotation sign convention not independently verified; mixed holdout is now inspected development data; assumed noise floors; local covariance not calibrated and no official score.')
    (out/'joint_fit.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,indent=2));print('SAVED:',out/'joint_fit.json')

if __name__=='__main__':main()
