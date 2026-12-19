"""IntelliProbe native online extension of the verified integrated AFM detector."""
from pathlib import Path
import joblib,numpy as np
from integrated_detector import Detector as BaselineDetector, BASE_THRESHOLD
from intelliprobe_features import NativeBank,STEP,VERSION
from intelliprobe_model import predict_local,predict_scan,window_signal,class_candidates,score_to_common

def load_native(path):
    native=joblib.load(Path(path).expanduser())
    if native['config']['version']!=VERSION:raise ValueError('Native model/feature version mismatch')
    for k in ('real','aug','scan_forest'):
        native['model'][k].n_jobs=1
    return native

class Detector(BaselineDetector):
    def __init__(self,info,models,geometry=True,native=None):
        super().__init__(info,models,geometry)
        if native is None:raise ValueError('Missing fitted IntelliProbe native model')
        self.native=native;self.native_bank=NativeBank(self.pitch);self.native_q={k:[] for k in ('real','mixed','aug','boost')}
        self.native_trigger_scores=[];self.native_alarm=-1;self.baseline_scores=[];self.baseline_alarm=-1
        self.rules=native['config'];self.rule=self.rules['alarm']
    def step(self,y,t,r):
        old_score,old_q=super().step(y,t,r)
        self.baseline_scores.append(old_score)
        if self.baseline_alarm<0 and old_score>=BASE_THRESHOLD:self.baseline_alarm=y
        if (y+1)%STEP==0:
            x=self.native_bank.update(np.asarray(self.t[-64:]),np.asarray(self.r[-64:]))
            if len(x)!=self.native['dimension']:raise ValueError('Native model feature mismatch')
            q=predict_local(self.native['model'],x[None])
            for k,v in q.items():self.native_q[k].append(v[0])
        if self.rule['mode']=='baseline':
            native_score=0.;score=old_score
        else:
            x=0.
            if self.native_q[self.rule['head']]:
                arr=np.asarray(self.native_q[self.rule['head']])
                x=window_signal(arr,self.rule['signal'],self.rule['alpha'],self.rule['persistence'])[-1]
            w=self.rule['native_weight']
            # Match training replay's held window + current causal base score.
            native_score=float(np.float32(w)*np.float32(x)+np.float32(1-w)*np.float32(self.base[-1]))
            s=float(score_to_common(native_score,self.rule['tau']))
            score=max(old_score,s) if self.rule['mode']=='union' else s
        self.native_trigger_scores.append(native_score)
        if self.native_alarm<0 and score>=BASE_THRESHOLD:self.native_alarm=y
        self.scores[-1]=score
        q=old_q
        if y==self.n-1:
            arr={k:np.asarray(v)[None] for k,v in self.native_q.items()}
            scan=predict_scan(self.native['model'],np.asarray(self.native_bank.features)[None])
            p=class_candidates(np.asarray(old_q)[None],scan,arr,np.array([self.native_alarm]))[self.rules['classifier']][0].astype(float)
            p/=p.sum()
            self.out['baseline_final_probability']=np.asarray(old_q)
            self.out['final_probability']=p
            self.out['predicted_class']=int(1+p[1:].argmax()) if self.native_alarm>=0 else 0
            self.rescue.alarm=self.native_alarm
            self.cp[-1]=p.copy()
            q=p
        return score,q
    def finalize(self):
        out=super().finalize()
        out['baseline_alarm']=self.baseline_alarm
        out['baseline_alarm_score']=np.asarray(self.baseline_scores)
        out['native_trigger_score']=np.asarray(self.native_trigger_scores)
        for k,v in self.native_q.items():out['native_local_'+k]=np.asarray(v)
        return enrich_geometry(out)

def enrich_geometry(out):
    """Explicit tip-height envelope and parameterized kernel when identifiable."""
    alarm=int(out['onset_line'])
    if alarm<0:return out
    # Prefer the latest envelope in a fully post-alarm window, and state when its
    # 192 acquired lines include pre-alarm material. Four lateral tiles are not
    # independent statistical replicates: their IQR is a consistency diagnostic.
    e=np.asarray(out['post_onset_envelope_lines'])
    flags=np.asarray(out['post_onset_envelope_fully_after_alarm'])
    for k in ('btr3','btr2','btr1'):
        key='post_onset_'+k+'_envelopes'
        if key in out and len(out[key]):
            i=int(np.flatnonzero(flags)[-1]) if flags.any() else len(e)-1
            maps=np.asarray(out[key][i])
            if np.isfinite(maps).all():
                out['estimated_tip_envelope_nm']=np.median(maps,axis=0)
                out['estimated_tip_tile_iqr_nm']=np.quantile(maps,.75,axis=0)-np.quantile(maps,.25,axis=0)
                out['estimated_tip_envelope_pitch_nm']=float(out[k+'_pitch'])
                out['estimated_tip_envelope_line']=int(e[i])
                out['estimated_tip_envelope_fully_post_alarm']=bool(flags[i])
                out['estimated_tip_envelope_method']=np.array(k)
                break
    G=np.asarray(out['post_onset_geometry'])
    if not len(G) or not np.isfinite(G).all():return out
    z=np.median(G[-min(4,len(G)):],axis=0)
    out['estimated_tip_parameters']=z
    out['estimated_tip_parameter_window_range']=np.ptp(G[-min(4,len(G)):],axis=0)
    # Parametric contact envelope for named mechanisms; adsorption remains a
    # free-form BTR envelope because no verified debris lobe reconstruction exists.
    cl=int(out['predicted_class'])
    if cl in (1,2,3):
        from engine.tips import TipState,tip_kernel
        radius=float(np.clip(z[0],.5,80.));plateau=float(np.clip(z[1],0,40.)) if cl==2 else 0.
        second=None
        if cl==3:
            a=.5*np.arctan2(z[5],z[4]);d=float(np.clip(z[3],0,80.))
            second=(d*np.cos(a),d*np.sin(a),float(np.clip(z[6],0.,10.)),float(np.clip(z[7],.5,20.)))
        s=TipState(radius_nm=radius,plateau_radius_nm=plateau,second_apex=second)
        out['estimated_parametric_kernel_nm']=tip_kernel(s,1.,64).astype('f4')
        out['estimated_parametric_kernel_pitch_nm']=1.
        out['estimated_parametric_kernel_axial_ambiguity']=bool(cl==3)
    return out
