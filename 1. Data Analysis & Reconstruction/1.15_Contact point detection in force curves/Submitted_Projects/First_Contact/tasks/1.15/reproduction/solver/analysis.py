#!/usr/bin/env python3
"""Bounded real-map contact-height analysis. Run development, freeze, then final once."""
import os,sys,json,glob,hashlib,importlib.util
from pathlib import Path
import numpy as np,h5py
from scipy.stats import spearmanr
from scipy.ndimage import gaussian_filter,gaussian_filter1d,median_filter,shift as image_shift
ROOT=Path(__file__).resolve().parent
DATA=Path(os.environ["NHF_DIR"])
FILES=sorted(DATA.glob('*.nhf'))
DEV={FILES[0].name,FILES[2].name,FILES[3].name}
V3=ROOT/"detector.py"
spec=importlib.util.spec_from_file_location('v3_readonly',V3);v3=importlib.util.module_from_spec(spec);spec.loader.exec_module(v3)
METHODS=('physics_v3','learned_old','two_line','threshold_3sigma','variance_ratio','peak_phase','constant','physical_prior','shrink_25','shrink_50','shrink_75')

def channel(group,name):
    return next(ds for ds in group.values() if isinstance(ds,h5py.Dataset) and ds.attrs.get('signal_name')==name)
def scale(ds):
    if np.issubdtype(ds.dtype,np.floating):return 1.0
    return float(ds.attrs['signal_calibration_max'])/(32768 if ds.dtype.itemsize==2 else 2**31)
def read_map(path):
    with h5py.File(path) as f:
        g=f['group_0000']; sg=[g['subgroup_0000'],g['subgroup_0001']]
        wave_ds=channel(g,'WaveMode Free Wave');wave=wave_ds[:].astype(float)*scale(wave_ds)*1e9
        L=len(wave);sens=float(g.attrs['spm_probe_calibration_deflection_sensitivity']);k=float(g.attrs['spm_probe_calibration_spring_constant']);rate=float(g.attrs['scan_line_rate']);setpoint=float(g.attrs['z_ctrl_setpoint_value']);freq=float(g.attrs['wavemode_frequency'])
        n=int(np.sqrt(channel(sg[0],'Topography').size)); stride=4; idx=np.arange(0,n,stride);m=len(idx)
        sides=[]
        for s in sg:
            topfull=channel(s,'Topography')[:].reshape(n,n)*1e9;top=topfull[::stride,::stride]
            zd=channel(s,'Position Z');z=zd[:].reshape(n,n)[::stride,::stride]*scale(zd)*1e9
            ed=channel(s,'Z-Controller In');errfull=ed[:].reshape(n,n)*scale(ed);err=errfull[::stride,::stride]
            fd=channel(s,'Fast In Deflection (16bit)')
            curves=np.empty((m,m,L),dtype=np.int16)
            for i,r in enumerate(idx):
                # One physical scan row at a time; no large whole-dataset read.
                curves[i]=fd[int(r*n*L):int((r+1)*n*L)].reshape(n,L)[::stride]
            defl=curves.astype(np.float32)*(5/32768*sens*1e9)
            # Free baseline is robustly estimated before approach interaction.
            resid=defl-wave[None,None,:]
            resid-=np.median(resid[...,:max(6,L//12)],axis=-1,keepdims=True)
            sides.append({'top':top,'topfull':topfull,'z':z,'err':err,'errfull':errfull,'resid':resid,'force':resid*k})
        return {'sides':sides,'wave':wave,'n':n,'m':m,'sens':sens,'k':k,'rate':rate,'setpoint':setpoint,'freq':freq,'path':path.name}

def resample(y):
    n,L=y.shape; x=np.linspace(0,L-1,150);lo=np.floor(x).astype(int);hi=np.minimum(lo+1,L-1);a=x-lo
    return y[:,lo]*(1-a)+y[:,hi]*a

def fast_baselines(y):
    # y: n x 150; candidate search on approach 0:75.
    a=y[:,:76];n=len(a);base=np.median(a[:,:12],1);d=np.diff(a[:,:12],axis=1);sig=np.maximum(1.4826*np.median(np.abs(d-np.median(d,axis=1)[:,None]),axis=1)/np.sqrt(2),.12)
    hit=a>base[:,None]+3*sig[:,None];thr=np.where(hit.any(1),hit.argmax(1),75).astype(float)
    t=np.arange(76);cs=np.c_[np.zeros(n),np.cumsum(a,axis=1)];cs2=np.c_[np.zeros(n),np.cumsum(a*a,axis=1)];cst=np.c_[np.zeros(n),np.cumsum(a*t,axis=1)]
    best=np.full(n,np.inf);tw=np.full(n,50.)
    vrbest=np.full(n,-np.inf);vr=np.full(n,50.)
    def fit_sse(count,sx,sxx,sy,sxy,syy):
        det=np.maximum(count*sxx-sx*sx,1e-8)
        b=(count*sxy-sx*sy)/det;inter=(sy-b*sx)/count
        return syy-inter*sy-b*sxy
    for c in range(12,65):
        count=c;sx=t[:c].sum();sxx=(t[:c]**2).sum();e1=fit_sse(count,sx,sxx,cs[:,c],cst[:,c],cs2[:,c])
        count=76-c;sx=t[c:].sum();sxx=(t[c:]**2).sum();e2=fit_sse(count,sx,sxx,cs[:,76]-cs[:,c],cst[:,76]-cst[:,c],cs2[:,76]-cs2[:,c]);e=e1+e2
        use=e<best;best[use]=e[use];tw[use]=c
        b=a[:,c-12:c];q=a[:,c:c+12];ratio=np.var(q,axis=1)/(np.var(b,axis=1)+1e-4);use=ratio>vrbest;vrbest[use]=ratio[use];vr[use]=c
    return tw,thr,vr

def predict_all(side,wave,config):
    y=side['force'].reshape(-1,len(wave));yr=resample(y)
    # Clip only extreme corrupted values; all methods receive the same input.
    yr=np.nan_to_num(yr,nan=0,posinf=0,neginf=0)
    pred={k:np.empty(len(y)) for k in METHODS};width=np.empty(len(y));onset=np.empty(len(y));
    for i in range(0,len(y),512):
        q=yr[i:i+512];p=v3.predict(q,temperature=4.0,interval_scale=2.5948787184891495)
        pred['physics_v3'][i:i+512]=p['position'];width[i:i+512]=p['hi90']-p['lo90']
        tw,thr,vr=fast_baselines(q);pred['two_line'][i:i+512]=tw;pred['threshold_3sigma'][i:i+512]=thr;pred['variance_ratio'][i:i+512]=vr
        try:pred['learned_old'][i:i+512]=v3.old_learned(q,turn=75)
        except Exception:pred['learned_old'][i:i+512]=np.nan
        pred['peak_phase'][i:i+512]=np.argmax(q[:,:76],axis=1)
        # Earliest persistent upward interaction jump, with noise-adaptive threshold.
        sm=gaussian_filter1d(q[:,:76],1.2,axis=1);dif=np.diff(sm,axis=1)
        noise=np.maximum(1.4826*np.median(np.abs(dif[:,2:16]-np.median(dif[:,2:16],axis=1)[:,None]),axis=1),.05)
        mx=np.max(np.maximum(dif[:,12:67],0),axis=1)
        gate=np.maximum(4*noise,.28*mx)
        rise=(sm[:,5:]-sm[:,:-5]);good=(dif>gate[:,None])
        good[:,:12]=False;good[:,67:]=False
        for j in range(len(q)):
            hits=np.flatnonzero(good[j]);chosen=np.nan
            for h in hits:
                if h>=5 and h+5<76 and sm[j,h+5]-sm[j,h-5]>5*noise[j]:chosen=float(h);break
            onset[i+j]=chosen
    m=side['top'].shape[0]
    for key in pred:pred[key]=pred[key].reshape(m,m)
    width=width.reshape(m,m)
    c=pred['physics_v3']
    # A weak local prior: clip isolated estimate excursions to 4 samples around a 3x3 median.
    # Full local median tests whether isolated curve fits are the failure mode.
    onset=onset.reshape(m,m)
    pred['physical_prior']=median_filter(c,size=3,mode='nearest')
    pred['constant'][:]=float(config.get('constant_phase',45.0))
    for pct in (25,50,75):pred[f'shrink_{pct}']=pred['constant']+(pct/100)*(c-pred['constant'])
    return pred,width

def height(top,p,wave):
    # 150-bin detector position -> original wave index; centering is immaterial to line-offset fit.
    x=np.arange(len(wave));phase=np.clip(p,0,149)*(len(wave)-1)/149
    w=np.interp(phase,x,wave)
    return top+w

def aligned(a,dy,dx):
    m=a.shape[0];out=np.full_like(a,np.nan,dtype=float)
    ys=slice(max(0,dy),min(m,m+dy)); xs=slice(max(0,dx),min(m,m+dx));srcy=slice(max(0,-dy),min(m,m-dy));srcx=slice(max(0,-dx),min(m,m-dx))
    out[ys,xs]=a[srcy,srcx]
    return out

def residual(a,b,mask=None):
    d=a-b;ok=np.isfinite(d) if mask is None else mask&np.isfinite(d)
    # Remove x plane robustly after per-row offsets; row offsets absorb y plane.
    r=d.copy();r[~ok]=np.nan;line=np.zeros(len(r));has=np.any(ok,axis=1);line[has]=np.nanmedian(r[has],axis=1);r-=line[:,None]
    x=np.broadcast_to(np.arange(d.shape[1]),d.shape);xx=x[ok];yy=r[ok]
    slope=np.median((yy[xx>np.median(xx)]-np.median(yy[xx>np.median(xx)]))) if False else np.polyfit(xx,yy,1)[0]
    r-=slope*(x-np.median(xx))
    return r

def register(a,b):
    best=(np.inf,0,0)
    for dy in range(-5,6):
        for dx in range(-5,6):
            z=residual(a,aligned(b,dy,dx));v=np.nanmedian(np.abs(z))
            if v<best[0]:best=(v,dy,dx)
    return best[1:]

def corr(a,b,mask):
    ok=mask&np.isfinite(a)&np.isfinite(b)
    if ok.sum()<10:return float('nan')
    return float(spearmanr(a[ok],b[ok]).statistic)

def evaluate_map(path,config):
    data=read_map(path);f,b=data['sides'];wave=data['wave'];m=data['m'];dy,dx=register(f['topfull'],b['topfull'])
    bt=aligned(b['topfull'],dy,dx)[::4,::4]
    def align_correction(c):return image_shift(c,shift=(dy/4,dx/4),order=1,mode='constant',cval=np.nan,prefilter=False)
    raw=residual(f['top'],bt);valid=np.isfinite(raw)
    gy,gx=np.gradient(gaussian_filter(f['top'],1));grad=np.hypot(gy,gx)
    e=f['err']-aligned(b['errfull'],dy,dx)[::4,::4]
    pf,wf=predict_all(f,wave,config);pb,wb=predict_all(b,wave,config)
    invalid={};basevalid=valid.copy()
    for key in METHODS:
        present=np.isfinite(pf[key])&np.isfinite(align_correction(pb[key]))
        invalid[key]=int(np.sum(basevalid&~present));valid&=present
    if valid.sum()<100:raise ValueError('fewer than 100 common valid pixels across methods')
    steep=valid&(grad>=np.nanquantile(grad[valid],.75));flat=valid&(grad<=np.nanquantile(grad[valid],.25))
    out={'map':path.name,'material':'SBS-PS' if 'SBS-PS' in path.name else 'PS-LDPE','pixels':int(valid.sum()),'steep_pixels':int(steep.sum()),'excluded_pixels_by_method_before_common_mask':invalid,'shift':[dy,dx],'scan_rate_hz':data['rate'],'setpoint_v':data['setpoint'],'wave_frequency_hz':data['freq'],'raw_all_nm':float(np.nanmedian(np.abs(raw[valid]))),'raw_steep_nm':float(np.nanmedian(np.abs(raw[steep]))),'raw_flat_nm':float(np.nanmedian(np.abs(raw[flat]))),'raw_slope_rho':corr(raw,gx,valid),'raw_feedback_rho':corr(raw,e,valid),'methods':{}}
    # Difference from constant wave phase is the physically meaningful correction.
    const=height(np.zeros_like(f['top']),np.full((m,m),config.get('constant_phase',45.)),wave)
    for key in METHODS:
        a=f['top']+height(np.zeros_like(f['top']),pf[key],wave)-const
        q=b['top']+height(np.zeros_like(b['top']),pb[key],wave)-const
        q_aligned=bt+align_correction(q-b['top'])
        rr=residual(a,q_aligned,valid)
        out['methods'][key]={'all_nm':float(np.nanmedian(np.abs(rr[valid]))),'steep_nm':float(np.nanmedian(np.abs(rr[steep]))),'feedback_rho':corr(rr,e,valid),'correction_median_abs_nm':float(np.nanmedian(np.abs(a-f['top']))),'phase_width_median_samples':float(np.nanmedian(wf)) if key in ('physics_v3','physical_prior') else None}
        if key==config['candidate']:
            # Matched slope-bin shuffle, same curve phase distribution, fixed registration.
            rng=np.random.default_rng(115);sh=pf[key].copy();sb=pb[key].copy();bins=np.quantile(gx[valid],[0,.25,.5,.75,1])
            for lo,hi in zip(bins[:-1],bins[1:]):
                ids=np.flatnonzero(valid&(gx>=lo)&(gx<=hi));ii=np.unravel_index(ids,(m,m))
                sh[ii]=sh.flat[rng.permutation(ids)];sb[ii]=sb.flat[rng.permutation(ids)]
            sa=f['top']+height(np.zeros_like(f['top']),sh,wave)-const;sq=b['top']+height(np.zeros_like(b['top']),sb,wave)-const
            sr=residual(sa,bt+align_correction(sq-b['top']),valid);wr=residual(f['top']-(a-f['top']),bt-align_correction(q-b['top']),valid)
            smoother=gaussian_filter(pf[key],1);smoother_b=gaussian_filter(pb[key],1)
            smooth_a=f['top']+height(np.zeros_like(f['top']),smoother,wave)-const
            smooth_b=b['top']+height(np.zeros_like(b['top']),smoother_b,wave)-const
            smooth_res=residual(smooth_a,bt+align_correction(smooth_b-b['top']),valid)
            raw_smooth=residual(gaussian_filter(f['topfull'],4)[::4,::4],aligned(gaussian_filter(b['topfull'],4),dy,dx)[::4,::4],valid)
            out['controls']={'shuffle_steep_nm':float(np.nanmedian(np.abs(sr[steep]))),'wrong_sign_steep_nm':float(np.nanmedian(np.abs(wr[steep]))),'smoothed_estimate_steep_nm':float(np.nanmedian(np.abs(smooth_res[steep]))),'smoothed_raw_steep_nm':float(np.nanmedian(np.abs(raw_smooth[steep])))}
            # Preserve edge contrast at the same steep pixels and fine roughness.
            edge=steep[:,:-1]&steep[:,1:]
            out['controls']['step_retention']=float(np.nanmedian(np.abs(np.diff(a,axis=1))[edge]))/max(float(np.nanmedian(np.abs(np.diff(f['top'],axis=1))[edge])),1e-9)
            out['controls']['roughness_retention']=float(np.nanmedian(np.abs(a-gaussian_filter(a,1))))/max(float(np.nanmedian(np.abs(f['top']-gaussian_filter(f['top'],1)))),1e-9)
            bothw=(wf+align_correction(wb))/2
            out['uncertainty_kept']={str(frac):float(np.nanmedian(np.abs(rr[steep&(bothw<=np.nanquantile(bothw[valid],frac))]))) for frac in (1,.75,.5)}
            # Row-level paired score for block bootstrap; stored only compactly.
            out['rows']=[{'raw':float(np.nanmedian(np.abs(raw[r,steep[r]]))) if steep[r].any() else None,'candidate':float(np.nanmedian(np.abs(rr[r,steep[r]]))) if steep[r].any() else None} for r in range(m)]
            # Relative stiffness from force at a fixed 5-sample post-contact displacement.
            yr=resample(f['force'].reshape(-1,len(wave))).reshape(m,m,150)
            def stiffness(c):
                at=np.clip(np.round(c+5).astype(int),0,74);start=np.clip(np.round(c).astype(int),0,74)
                return (np.take_along_axis(yr,at[...,None],-1)[...,0]-np.take_along_axis(yr,start[...,None],-1)[...,0])/5
            ko=stiffness(pf['learned_old']);kn=stiffness(pf[key]);out['relative_stiffness_change_pct_vs_old']=float(100*np.nanmedian((kn-ko)/np.maximum(np.abs(ko),1e-5)))
    return out

def main():
    mode=sys.argv[1];config=json.loads((ROOT/'config.json').read_text())
    names=DEV if mode=='dev' else {p.name for p in FILES}-DEV
    results=[]
    for p in FILES:
        if p.name not in names:continue
        print('MAP',p.name,flush=True)
        try:out=evaluate_map(p,config);results.append(out);print('SCORE',out['raw_steep_nm'],out['methods']['physics_v3']['steep_nm'],out['methods']['physical_prior']['steep_nm'],flush=True)
        except Exception as ex:results.append({'map':p.name,'failure':repr(ex)});print('FAIL',repr(ex),flush=True)
    (ROOT/('development.json' if mode=='dev' else 'per_map_final.json')).write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
