"""Step 4-2: measure with the chosen technique and save overlay images. Rule checks assign pass/caution/hold."""
import sys,json,csv,os,cv2,numpy as np,warnings
warnings.filterwarnings('ignore'); sys.path.insert(0,'/work/pilot/scripts'); import measure
R='/work/pilot/'; TEN=set(json.load(open(R+'data/step3_papers.json')))
rows=[r for r in csv.DictReader(open(R+'data/panels.csv')) if r['paper'] in TEN and r['x0']!='']
A=json.load(open(R+'data/step4_choose_qwen7b.json')); B=json.load(open(R+'data/step4_choose_qwen32b.json'))
os.makedirs(R+'data/step4_overlays',exist_ok=True); out=[]
ALT={'pore':'local','particle':'local','fiber':'local','crack':None}
for r in rows:
    pid=r['panel_id']; ta=A[pid].get('technique'); tb=B[pid].get('technique'); tech=ta if ta in measure.TECH else tb
    d=dict(panel_id=pid,paper=r['paper'],item_id=r['item_id'],label=r['label'],technique=tech,tech_agree=int(ta==tb),um_per_px=r['um_per_px'],scale_status=r['scale_status'])
    if tech not in measure.TECH: d.update(status='hold',flags='no technique'); out.append(d); continue
    im=cv2.imread(R+f"data/panels/{pid.replace(chr(47),'__')}.png")
    v,ov=measure.TECH[tech](im); alt=None
    if ALT[tech]: alt,_=measure.TECH[tech](im,ALT[tech])
    side=np.hstack([im,np.full((im.shape[0],6,3),255,np.uint8),ov]); cv2.imwrite(R+f"data/step4_overlays/{pid.replace(chr(47),'__')}.jpg",side,[cv2.IMWRITE_JPEG_QUALITY,88])
    key={'pore':'area_fraction','particle':'d_median_px','fiber':'d_median_px','crack':'density_per_px'}[tech]
    val=v.get(key); flags=[]
    if not ta==tb: flags.append('technique: models disagree')
    if v['valid_frac']<0.5: flags.append('usable area <50%')
    if val is None: flags.append('no value')
    if tech in('pore','particle') and v.get('n',0)<8: flags.append('fewer than 8 objects')
    if tech=='pore' and not (0.01<=v['area_fraction']<=0.6): flags.append('area fraction out of range')
    if tech=='particle' and not (0.05<=v['area_fraction']<=0.9): flags.append('area fraction out of range')
    if tech=='fiber' and (val is None or val<3): flags.append('fiber width <3px')
    if tech=='fiber' and not (0.03<=v['area_fraction']<=0.75): flags.append('area fraction out of range')
    if alt is not None and val and alt.get(key):
        rel=abs(alt[key]-val)/max(val,1e-9); d['alt_value']=alt[key]; d['alt_rel_diff']=round(rel,3)
        if rel>0.35: flags.append('two methods differ by >35%')
    need_len=tech in('particle','fiber','crack') or True
    um=float(r['um_per_px']) if r['um_per_px'] else None
    d.update(metric=key,value_px=val,n=v.get('n',''),area_fraction=round(v['area_fraction'],4))
    if um:
        if tech in('particle','fiber'): d['value_um']=round(val*um,5) if val else ''
        if tech=='pore': d['pore_d_median_um']=round(v['d_median_px']*um,5) if v.get('d_median_px') else ''
        if tech=='crack': d['crack_len_per_um2']=val/(um) if val else ''
    else:
        if tech!='pore': flags.append('no length per px')
    hard={'no value','usable area <50%','fiber width <3px'}
    d['flags']='; '.join(flags); d['status']='hold' if (hard&set(flags) or len(flags)>=3) else ('caution' if flags else 'pass'); out.append(d)
keys=[];[keys.append(k) for d in out for k in d if k not in keys]
w=csv.DictWriter(open(R+'data/measurements.csv','w'),fieldnames=keys); w.writeheader(); w.writerows(out)
import collections; print(len(out),collections.Counter(d['status'] for d in out)); print(collections.Counter(d['technique'] for d in out))
print(collections.Counter(f for d in out for f in d['flags'].split('; ') if f).most_common())
