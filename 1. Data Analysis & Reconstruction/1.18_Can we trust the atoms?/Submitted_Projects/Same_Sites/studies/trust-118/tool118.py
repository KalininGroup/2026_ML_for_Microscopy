"""The shipped trust tool. Post hoc: written after the registered evaluation, see POSTHOC.md.
It reuses the registered finder calls and signals from trust118.py, and changes three things:
the cutoff margin is clipped to the range of a normally scaled map, the model is the refit from repair.py,
and the bias bound refuses more cases. NumPy and SciPy only.

    import tool118
    out = tool118.decide(image, pixel_pm=17.1)
    out = tool118.decide(image, pixel_pm=15.625, physics=dict(thickness_nm=(3.1, 6.2), oxygen='stays', apparent_pm=6.0))
"""
import json,sys
from pathlib import Path
import numpy as np
import trust118 as T
HERE=Path(__file__).resolve().parent;CAL=HERE.parent/'physics-118'/'calibration.json'
DECISIONS=('Trust measurement','Re-acquire / adjust denoising','Reject column pair')
SHIFT=('Apply bias bound / calibrate','Uncalibrated')
# Added 17 December 2026, after final.lock.json. See RELEASE.md. The decision strings above are unchanged.
LABELS={'Trust measurement':'Kept by both pipelines','Re-acquire / adjust denoising':'Dropped by smoothing, scored as a column','Reject column pair':'Dropped or unusable'}
CAVEAT=('These labels compare two detector outputs on one image. They do not test whether the image shows atomic columns: '
        'the tool returns "Trust measurement" for spacings in pure Gaussian noise and in a contrast-inverted frame (validity.json). Use it to audit a frame you already believe is a lattice image.')
SIMULATED_PM=(5.,20.)   # Ti shifts that were rendered; the opposed case exists at 10 pm only
# Added 17 December 2026 after the defocus series in convergence-118. Post hoc. The calibration was rendered at zero defocus only.
FOCUS=('zero','within 4 nm','unknown');DEFOCUS=HERE.parent/'convergence-118'/'results.json'
def focus_series():
    """Gains at the one plane of the defocus series (3.1 nm, 10 pm shifts, 8 configurations in 4 blocks), or None without the file.
    'stays' and 'follows' are the envelopes of the 95% intervals at -4, -2, 0, +2 and +4 nm. 'means' maps each simulated defocus to the Ti-only mean."""
    if not DEFOCUS.exists():return None
    r=json.loads(DEFOCUS.read_text());d=r['defocus'];i=r['nm'].index(d['plane_nm']);by=d['by_defocus_nm'];near=[k for k in by if abs(float(k))<=4]
    env=lambda s:(min(by[k][s]['lo'][i] for k in near),max(by[k][s]['hi'][i] for k in near))
    return dict(plane_nm=d['plane_nm'],stays=env('Ti'),follows=env('joint'),means={float(k):by[k]['Ti']['mean'][i] for k in by})
def focus_text():
    f=focus_series()
    if f is None:return 'the gains were simulated at zero defocus only'
    m=f['means'];return 'at %.1f nm a Ti-only shift reads %.2f of its size at -4 nm defocus, %.2f at +4 nm and %.2f at +8 nm'%(f['plane_nm'],m[-4.],m[4.],m[8.])
def model():
    m=json.loads((HERE/'repair.json').read_text())['model'];m['margin_clip']=[-.25,1.75];return m
def score(X,m=None):
    m=m or model();X=np.array(X,float).reshape(-1,4);X[:,1]=np.clip(X[:,1],*m['margin_clip']);return ((X-m['mean'])/np.array(m['scale']))@np.array(m['weights'])+m['bias']
def bias_bound(apparent_pm,thickness_nm,oxygen='unknown',readout='fit',pixel_pm=15.625,regime=True,focus='zero'):
    """Range of true Ti shifts (pm) for an apparent Ti-O column shift. Always returns a dict with 'status':
    'calibrated' with gain and true_pm, or 'uncalibrated' with the reason.
    oxygen is 'stays', 'follows' or 'opposite' (oxygen moves against Ti by the same amount; one 10 pm case was simulated).
    true_pm holds magnitudes. true_pm_signed carries the sign of the apparent shift.
    focus is 'zero' (probe focused on the entrance surface, as calibrated), 'within 4 nm' (answers at 3.1 nm only, with a wider interval) or 'unknown' (no range)."""
    no=lambda why:dict(status='uncalibrated',reason=why)
    try:apparent_pm=float(apparent_pm);tt=np.asarray(thickness_nm,float)
    except (TypeError,ValueError):return no('the apparent shift and the thickness must be numbers')
    if not np.isfinite(apparent_pm) or not np.isfinite(tt).all():return no('the apparent shift and the thickness must be finite numbers')
    if not regime:return no('outside the simulated regime')
    if readout!='fit' or abs(pixel_pm-15.625)>1e-6:return no('the gains were read with the archived Gaussian fit at 15.625 pm per pixel')
    if oxygen not in('follows','stays','opposite'):return no('oxygen behaviour unknown: an oxygen-only shift of 10 pm reads as 2 to 4 pm with no Ti shift, so no range can be given')
    if focus not in FOCUS:return no('focus must be one of: '+', '.join(FOCUS))
    if focus=='unknown':return no('focus unknown, and the gain depends on it: '+focus_text())
    if not CAL.exists():return no('no calibration file')
    c=json.loads(CAL.read_text());lo_t,hi_t=(thickness_nm if np.ndim(thickness_nm) else (thickness_nm,thickness_nm))
    use=[k for k,t in enumerate(c['nm']) if lo_t-1e-9<=t<=hi_t+1e-9]
    if not use:return no('no simulated thickness in this range')
    bad=[c['nm'][k] for k in use if not c['valid'][k]]
    if bad:return no('simulated planes at %s nm failed a gate'%', '.join(map(str,bad)))
    floor=max(c['noise_floor_pm'][k] for k in use)
    if abs(apparent_pm)<floor:return no('apparent shift below the thermal null spread of %.1f pm'%floor)
    keys=dict(follows=['joint10'],stays=['Ti5','Ti10','Ti20'],opposite=['opp10'])[oxygen]
    lo=min(c['gains'][k]['lo'][i] for k in keys for i in use);hi=max(c['gains'][k]['hi'][i] for k in keys for i in use);a=abs(apparent_pm)
    if focus=='within 4 nm':
        f=focus_series()
        if f is None:return no('no defocus series file')
        if oxygen=='opposite':return no('the opposed case was simulated at zero defocus only')
        if [c['nm'][i] for i in use]!=[f['plane_nm']]:return no('the defocus series covers %.1f nm only'%f['plane_nm'])
        lo=min(lo,f[oxygen][0]);hi=max(hi,f[oxygen][1])
    if lo<=0:return no('the gain interval reaches zero, so no range can be given')
    true=(a/hi,a/lo);sim=(10.,10.) if oxygen=='opposite' else SIMULATED_PM
    if true[0]>sim[1] or true[1]<sim[0]:
        return no('the implied Ti shift of %.1f to %.1f pm lies outside what was simulated (%s)'%(*true,'10 pm only for the opposed case' if oxygen=='opposite' else '%g to %g pm'%sim))
    partly=bool(true[0]<sim[0] or true[1]>sim[1]);sg=float(np.sign(apparent_pm))
    note='model bound, not a measured correction; the floor is frozen-phonon sampling scatter, not experimental noise'
    if partly and oxygen!='opposite':note+='; part of this range lies outside the simulated %g to %g pm and is an extrapolation'%sim
    out=dict(status='calibrated',gain=(lo,hi),true_pm=true,true_pm_signed=tuple(sorted((sg*true[0],sg*true[1]))),sign=sg,planes_nm=[c['nm'][i] for i in use],noise_floor_pm=floor,
             partly_outside_simulated=partly and oxygen!='opposite',note=note)
    out['focus']=('zero defocus, probe focused on the entrance surface. Away from it this range does not hold: '+focus_text()) if focus=='zero' else \
        ('defocus between -4 and +4 nm. The interval is widened to cover five simulated settings at 10 pm and 8 configurations; added after the results were read')
    if oxygen=='stays':
        o=c['gains']['opp10'];out['assumes']='oxygen does not move. If oxygen moves against Ti the gain is %.2f to %.2f at these planes (one 10 pm case), which this range does not cover'%(min(o['lo'][i] for i in use),max(o['hi'][i] for i in use))
    if oxygen=='opposite':out['assumes']='oxygen moves against Ti by the same amount. Only a 10 pm case was simulated'
    return out
def decide(image,pixel_pm=None,threshold=None,physics=None):
    """One record per raw nearest-neighbour spacing, plus one decision for a declared shift measurement.
    physics, if given, declares a Ti-O column shift that the user read with the archived Gaussian fit at 15.625 pm per pixel:
    dict(thickness_nm=(lo,hi), oxygen='stays'|'follows'|'opposite'|'unknown', apparent_pm=float, readout='fit', pixel_pm=15.625, focus='zero'|'within 4 nm'|'unknown').
    The bound applies to that shift only. Spacings come from the starter's centroids and are never corrected."""
    det=T.detect(np.asarray(image,float));s=T.signals(det);m=model();thr=m['threshold'] if threshold is None else threshold;sc=score(s['X'],m) if len(s['e']) else np.empty(0);out=[]
    bound=None
    if physics is not None:
        bound=bias_bound(physics.get('apparent_pm',0.),physics.get('thickness_nm',(0,0)),physics.get('oxygen','unknown'),physics.get('readout','fit'),physics.get('pixel_pm',15.625),physics.get('regime',True),physics.get('focus','zero'))
    for k,(i,j) in enumerate(s['e']):
        a,b=s['link'][i],s['link'][j];rec=dict(pair=[int(i),int(j)],raw_px=float(s['length'][k]),score=float(sc[k]),signals=dict(zip(T.NAMES,map(float,s['X'][k]))))
        if s['length'][k]<=T.LINK:rec.update(decision=DECISIONS[2],reason='raw endpoints within 1 px',value_px=None,source=None)
        elif a>=0 and b>=0:
            v=float(np.hypot(*(det['enh'][a]-det['enh'][b])))
            rec.update(decision=DECISIONS[0],reason='both endpoints kept by enhancement',value_px=v,source='enhanced')
        elif sc[k]>=thr:rec.update(decision=DECISIONS[1],reason='enhancement dropped an endpoint that looks like a real column',value_px=float(s['length'][k]),source='raw fallback')
        else:rec.update(decision=DECISIONS[2],reason='enhancement dropped an endpoint that looks spurious',value_px=None,source=None)
        if pixel_pm and rec['value_px'] is not None:rec['value_pm']=rec['value_px']*pixel_pm
        rec['display']=LABELS[rec['decision']]
        out.append(rec)
    return dict(caveat=CAVEAT,pairs=out,raw=det['raw'].tolist(),enhanced=det['enh'].tolist(),image_confidence=det['image_confidence'],bias_bound=bound,threshold=thr,
                shift_decision=None if bound is None else (SHIFT[0] if bound['status']=='calibrated' else SHIFT[1]),
                counts={d:sum(r['decision']==d for r in out) for d in DECISIONS})
if __name__=='__main__':
    im=np.load(sys.argv[1]);im=im[im.files[0]] if hasattr(im,'files') else im
    print(json.dumps(decide(im,pixel_pm=float(sys.argv[2]) if len(sys.argv)>2 else None)['counts'],indent=1))
