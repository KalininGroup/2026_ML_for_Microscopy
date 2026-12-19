"""Compute the same four values from SAM masks. Output: data/measurements_sam.csv, data/step4_overlays_sam/"""
import sys,json,csv,os,cv2,numpy as np,warnings
warnings.filterwarnings('ignore'); sys.path.insert(0,'/work/pilot/scripts'); import measure
from skimage import measure as skm
R='/work/pilot/'; SD=R+'data/step4_sam/vit_h/'; OD=R+'data/step4_overlays_sam/'; os.makedirs(OD,exist_ok=True)
old={r['panel_id']:r for r in csv.DictReader(open(R+'data/measurements.csv'))}; P={r['panel_id']:r for r in csv.DictReader(open(R+'data/panels.csv'))}
out=[]
for pid,o in old.items():
    f=SD+pid.replace('/','__')+'.npz'; tech=o['technique']; um=P[pid]['um_per_px']; um=float(um) if um else None
    d=dict(panel_id=pid,paper=o['paper'],item_id=o['item_id'],technique=tech,um_per_px=um or '')
    if not os.path.exists(f) or tech not in measure.TECH: d.update(status='hold',flags='no mask'); out.append(d); continue
    z=np.load(f); lab=z['lab']; s=float(z['scale']); im=cv2.imread(R+f"data/panels/{pid.replace('/','__')}.png")
    big=cv2.resize(im,(lab.shape[1],lab.shape[0]),interpolation=cv2.INTER_CUBIC) if s!=1 else im
    g,ok=measure.clean_region(big); A=ok.sum(); med=np.median(g[ok]) if A else 128
    keep=[]; 
    for r in skm.regionprops(lab,intensity_image=g):
        if r.area<max(20,2e-5*g.size) or r.area>0.25*g.size: continue
        cy,cx=map(int,r.centroid)
        if not ok[cy,cx]: continue
        ar=r.axis_major_length/max(1.0,r.axis_minor_length); dark=r.mean_intensity<med-18
        if tech=='particle' and r.solidity>0.6 and ar<4 and not dark: keep.append((r,2*np.sqrt(r.area/np.pi)))
        elif tech=='pore' and dark and r.solidity>0.5: keep.append((r,2*np.sqrt(r.area/np.pi)))
        elif tech=='fiber' and ar>=4 and not dark: keep.append((r,r.area/max(1.0,r.axis_major_length)))
        elif tech=='crack' and ar>=5 and dark: keep.append((r,r.axis_major_length))
    m=np.isin(lab,[r.label for r,_ in keep]); vals=np.array([v for _,v in keep])/s
    af=float(m.sum()/max(1,A)); n=len(keep)
    key={'pore':'area_fraction','particle':'d_median_px','fiber':'d_median_px','crack':'density_per_px'}[tech]
    val={'pore':af,'particle':float(np.median(vals)) if n else None,'fiber':float(np.median(vals)) if n else None,'crack':float(vals.sum()/max(1,A/s/s)) if n else 0.0}[tech]
    ov=measure.overlay(big,m,(0,0,255) if tech in('pore','crack') else (0,170,0),0.4); side=np.hstack([big,np.full((big.shape[0],6,3),255,np.uint8),ov]); cv2.imwrite(OD+pid.replace('/','__')+'.jpg',side,[cv2.IMWRITE_JPEG_QUALITY,85])
    flags=[]
    if ok.mean()<0.5: flags.append('usable area <50%')
    if val is None: flags.append('no value')
    if tech!='crack' and n<5: flags.append('fewer than 5 objects')
    if tech in('particle','fiber') and not um: flags.append('no length per px')
    d.update(metric=key,value_px=val if val is not None else '',n=n,area_fraction=round(af,4),n_masks=int(lab.max()))
    if um and tech in('particle','fiber') and val: d['value_um']=round(val*um,5)
    if um and tech=='pore' and n: d['pore_d_median_um']=round(float(np.median(vals))*um,5)
    d['flags']='; '.join(flags); d['status']='hold' if ({'no value','usable area <50%'}&set(flags) or (tech!='crack' and n<5)) else ('caution' if flags else 'pass'); out.append(d)
keys=[];[keys.append(k) for d in out for k in d if k not in keys]
w=csv.DictWriter(open(R+'data/measurements_sam.csv','w'),fieldnames=keys); w.writeheader(); w.writerows(out)
import collections; print(len(out),collections.Counter(d['status'] for d in out),collections.Counter((d['technique'],d['status']) for d in out))
