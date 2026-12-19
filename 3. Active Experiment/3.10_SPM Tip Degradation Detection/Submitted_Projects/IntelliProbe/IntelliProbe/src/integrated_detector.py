"""Latest causal raw-row adapter. Requires the original, trusted fitted models.
No label files or reference prediction tables are accessed by the detector.
Reference validation parity MUST be checked before using for grading.
"""
from pathlib import Path
from types import SimpleNamespace
import json, joblib, numpy as np
from threadpoolctl import threadpool_limits
import afm_line_detector as line
import afm_physics_noise as phy
import afm_physics_combined as comb
import afm_final_validation_fixed as fv
import afm_final_stretch as stretch
import afm_geometry_temporal_ensemble as geo
import afm_counterfactual_twin as twin
from stream_features import WindowBank, primitives
from apply_mechanism_rescue import BASE_THRESHOLD, RESCUE_THRESHOLD, final_class
ROOT=Path(__file__).resolve().parent.parent
PATHS={'C':'AFM_Physics_Combined/C_models.joblib','B':'AFM_Final_Validation/B750_frozen.joblib','L':'AFM_Line_Augmented_Surviving/line_augmented_model.joblib','small':'AFM_Final_Stretch/stretch_models.joblib','large':'AFM_Final_Stretch_2750/stretch_models.joblib','geo':'AFM_Geometry_Temporal/geometry_temporal_models.joblib','morph':'AFM_Counterfactual_Twin/counterfactual_models.joblib','btr1':'AFM_Blind_Tip/btr_calibration_models.joblib','btr2':'AFM_Blind_Tip_V2/btr_v2_calibration_models.joblib','btr3':'AFM_Blind_Tip_V3/btr_v3_calibration_models.joblib'}
CLASS_NAMES=['clean','gradual_blunting','abrupt_fracture','double_tip','debris_pickup']

def load_models(local, overrides=None, geometry=True):
    """Check exact expected paths; optional JSON overrides for Windows weights."""
    overrides=overrides or {};local=Path(local).expanduser();keys=list(PATHS) if geometry else list(PATHS)[:-2]
    paths={k:Path(overrides[k]).expanduser() if k in overrides else local/PATHS[k] for k in keys}
    paths['rescue']=Path(overrides.get('rescue',ROOT/'mechanism_line_head.joblib')).expanduser()
    for k in ('btr1','btr2','btr3'):
        if k in paths:
            portable=paths[k].with_name(paths[k].name.replace('.joblib','.portable.joblib'))
            if portable.is_file():paths[k]=portable
    missing=[f'{k}: {v}' for k,v in paths.items() if not v.is_file()]
    if missing:raise FileNotFoundError('Missing trusted fitted model(s), no CSV substitutes:\n'+'\n'.join(missing))
    def limit(x):
        if isinstance(x,dict):
            for v in x.values():limit(v)
        elif isinstance(x,(tuple,list)):
            for v in x:limit(v)
        elif hasattr(x,'n_jobs'):x.n_jobs=1
    models={}
    for k,v in paths.items():
        models[k]=__import__('btr_portable').load(v) if str(v).endswith('.portable.joblib') else joblib.load(v);limit(models[k]);print('Loaded',k,v,flush=True)
    for k,expected in [('small','mean_new60'),('large','M_new35')]:
        if models[k].get('selected')!=expected:raise ValueError(f'{k}: selected model mismatch; expected {expected}, found {models[k].get("selected")}')
    if models['C'].get('arm')!='C':raise ValueError('Wrong C model')
    if models['rescue'].n_features_in_!=33:raise ValueError('Wrong rescue feature dimension')
    for k in ['geo','morph']:
        if not np.array_equal(models[k]['E'],np.arange(15,1024,16)):raise ValueError(f'{k} incompatible window grid')
    return models

class Rescue:
    """One score per received line; first crossing is latched and never backdated."""
    def __init__(self,model):self.model=model;self.r=None;self.alarm=-1;self.n=0
    def step(self,q,m,old):
        q,m=np.asarray(q,float),np.asarray(m,float);base=.75*(1-q[0])+.25*float(old);L=[base];states=[]
        for i,v in enumerate((q,m)):
            for j,a in enumerate((.12,.035)):
                s=v.copy() if self.r is None else a*v+(1-a)*self.r[2*i+j];states.append(s);L.extend(s[1:]);L.extend(s[1:]-s[:1])
        self.r=states;prob=self.model.predict_proba(np.asarray(L,dtype='f4')[None,:])[0];r=.5*prob[3]+.5*base
        hit=base>=BASE_THRESHOLD or r>=RESCUE_THRESHOLD
        if hit and self.alarm<0:self.alarm=self.n
        self.n+=1
        # Common-threshold alarm score, not an independently calibrated probability.
        score=float(np.clip(max(base,r+BASE_THRESHOLD-RESCUE_THRESHOLD),0,1))
        return float(base),float(r),score

class Detector:
    def __init__(self,info,models,geometry=True):
        self.models=models;self.geometry=geometry;self.pitch=float(info['pixel_size_nm']);self.n=int(info.get('n_lines',1024));self.w=int(info.get('n_columns',1024))
        if self.n!=1024 or self.w!=1024 or self.pitch not in (1.,5.):raise ValueError('Expected 1024 x 1024, 1 or 5 nm/pixel; check organizer metadata')
        self.t=[];self.r=[];self.F=[];self.X=[];self.bank=WindowBank();self.D=None;self.q=np.array([1.,0,0,0,0],dtype='f4');self.m=self.q.copy();self.rescue=Rescue(models['rescue']);self.base=[];self.res=[];self.scores=[];self.old=[];self.gq=[];self.mq=[];self.cp=[];self.out=None
    def _context(self):
        E=np.asarray(self.bank.end);F=np.column_stack([np.asarray(self.X)[E],self.D]).astype('f4');return dict(F=F[None],pitch=np.array([self.pitch],'f4'))
    def _local(self,k):
        model=self.models[k]['local'];x=geo.context(self._context(),[0],model['sel'])[0,-1:];return stretch.prob(model['clf'],x)[0]
    def step(self,y,t,r):
        if y!=len(self.t) or y>=self.n:raise ValueError('Nonsequential line')
        t=np.array(t,dtype='f4',copy=True);r=np.array(r,dtype='f4',copy=True)
        if t.shape!=(self.w,) or r.shape!=(self.w,) or not np.isfinite(t).all() or not np.isfinite(r).all():raise ValueError('Invalid rows')
        self.t.append(t);self.r.append(r)
        f=primitives(np.asarray(self.t[-2:]),np.asarray(self.r[-2:]),self.pitch)[-1];self.F.append(f);F=np.asarray(self.F)
        M4=F[-4:].mean(0);M16=F[-16:].mean(0);M64=F[-64:].mean(0);ref=F[:64].mean(0);std=np.sqrt(np.maximum(0,(F[-16:]**2).mean(0)-M16**2));x=np.r_[f,M4,M16,M64,f-ref,M4-ref,M16-ref,M16-M64,std,self.pitch].astype('f4');self.X.append(x)
        if (y+1)%16==0:
            self.D=self.bank.update(np.asarray(self.t),np.asarray(self.r),self.pitch);self.q=self._local('geo');self.m=self._local('morph')
        c=self.models['C']['physics'];p0=1.
        if self.D is not None:
            a=np.r_[x,self.D[-1]][None,:];p=phy.probs(c['active'],a)[0]
            if c['residual'] is not None:p=(p+comb.normalize(c['residual'].predict(a)[:,:5])[0])/2
            p0=p[0]
        old=.5*((1-p0)+float(self.models['L']['model'].predict_proba(x[None,:])[0,1]));b,rscore,s=self.rescue.step(self.q,self.m,old);self.old.append(old);self.base.append(b);self.res.append(rscore);self.scores.append(s);self.gq.append(self.q.copy());self.mq.append(self.m.copy());q=self.q.copy()
        if y==self.n-1:q=self._finish_class()
        self.cp.append(q.copy());return s,q
    def _finish_class(self):
        import run_blind_tip_windows as b1
        X=np.asarray(self.X);D=self.D;E=np.asarray(self.bank.end);v=dict(X=X,D=D,E=E,S=phy.summ(X,D));C=self.models['C'];pC,pF,pp,G,_=comb.infer(C['physics'],v,C['legacy']);_,_,pM=fv.scan_prob(self.models['B'],v,C['legacy']);d=dict(F=np.column_stack([X[E],D])[None],S=v['S'][None]);a=SimpleNamespace(jobs=1);prob={}
        for k in ('small','large'):
            model=self.models[k];z=stretch.infer(model,d,a);arms=stretch.arms(z,pC[None],pM[None],pF[None]);prob[k]=arms[model['selected']][0]
        t,r=np.asarray(self.t),np.asarray(self.r);B1,e,raw,maps,pitch=b1.extract(t,r,self.pitch,2.,24);pB,_,g=b1.predict(self.models['btr1'],B1[None],e[None]);pB=pB[0];cl,p=final_class(prob['small'],prob['large'],pB,self.rescue.alarm);self.out=dict(predicted_class=cl,final_probability=p,small=prob['small'],large=prob['large'],btr1=pB,lines=E,baseline_geometry=G,btr1_lines=e,btr1_envelopes=maps,btr1_raw=raw,btr1_pitch=pitch);return p
    def finalize(self):
        if self.out is None:raise ValueError('Complete scan first')
        out=dict(**self.out,base_probability=np.asarray(self.base),rescue_score=np.asarray(self.res),alarm_score=np.asarray(self.scores),old=np.asarray(self.old),geo=np.asarray(self.gq),morph=np.asarray(self.mq),class_probabilities=np.asarray(self.cp),onset_line=self.rescue.alarm)
        E=out['lines'];base=out['baseline_geometry'].copy();data=self._context();a=SimpleNamespace(jobs=1);_,tw,_=twin.infer_local(self.models['morph']['local'],data,[0],a);tw=tw[0]*geo.SCALE
        # Exact selected rules on their matched 64-line grid. Values outside BTR
        # windows retain the conditional twin/base prediction; not a validated full-line RMSE.
        G=base.copy();G[:,0:2]=tw[:,0:2];G[:,7]=.75*base[:,7]+.25*tw[:,7];e=out['btr1_lines'];ix=np.searchsorted(E,e);assert np.array_equal(E[ix],e)
        if self.geometry and self.rescue.alarm>=0:
            import run_blind_tip_v2_windows as b2,run_blind_tip_v3_windows as b3
            t,r=np.asarray(self.t),np.asarray(self.r)
            for module,k,cols,w in [(b2,'btr2',[3],.5),(b3,'btr3',[4,5],.25),(b3,'btr3',[6],.5)]:
                if k+'_geometry' not in out:
                    X,ends,raw,maps,pitch=module.extract(t,r,self.pitch);assert np.array_equal(ends,e);_,_,b=module.predict(self.models[k],X[None],ends[None]);out[k+'_geometry']=b[0];out[k+'_envelopes']=maps;out[k+'_raw']=raw;out[k+'_pitch']=pitch;out[k+'_verification_fraction']=X[:,X.shape[1]//3-1]
                b=out[k+'_geometry'];z=base[np.ix_(ix,cols)];v=b[:,cols];G[np.ix_(ix,cols)]=np.where(np.isfinite(v),(1-w)*z+w*v,z)
        ids=np.searchsorted(E,np.arange(self.n),side='right')-1;rad=np.full(self.n,2.);ok=(ids>=0)&(self.rescue.alarm>=0)&(np.arange(self.n)>=self.rescue.alarm);rad[ok]=G[ids[ok],0];out['tip_radius_per_line']=rad
        out['post_onset_lines']=E[(E>=self.rescue.alarm)&(self.rescue.alarm>=0)];out['post_onset_geometry']=G[(E>=self.rescue.alarm)&(self.rescue.alarm>=0)];out['geometry_columns']=np.array(['radius_nm','plateau_nm','second_present','separation_nm','cos2angle','sin2angle','offset_nm','secondary_radius_nm','debris_present']);out['geometry_full_btr23']=bool(self.geometry and self.rescue.alarm>=0);out['geometry_matched_lines']=e;out['geometry_matched_values']=G[ix];mask=(e>=self.rescue.alarm)&(self.rescue.alarm>=0);out['post_onset_envelope_lines']=e[mask];out['post_onset_envelope_fully_after_alarm']=(e[mask]-191>=self.rescue.alarm);out['post_onset_btr1_envelopes']=out['btr1_envelopes'][mask];
        for k in ('btr2','btr3'):
            if k+'_envelopes' in out:out['post_onset_'+k+'_envelopes']=out[k+'_envelopes'][mask]
        return out
