"""Export exact HKL observations and diagnostic unscaled means. No ambiguity decision from intensities."""
import argparse,csv,hashlib,json,math,os,statistics,sys
from pathlib import Path
from collections import Counter,defaultdict

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def atomic(p,s):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(s,encoding='utf8');os.replace(t,p)
def dump(p,d):atomic(p,json.dumps(d,indent=2,allow_nan=False))
def table(p,rows,fields):
    t=p.with_suffix(p.suffix+'.tmp')
    with t.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    os.replace(t,p)
def sound(kind):
    try:
        import winsound
        for hz in {'success':[900,1400],'warning':[650,650],'error':[350,350,350]}[kind]:winsound.Beep(hz,180)
    except (ImportError,OSError,RuntimeError):pass

def hkl(r,b):return tuple(int(r[k+'_'+b]) for k in 'hkl')
def obs(r,b):
    return dict(frame=int(r['frame']),filename=r['filename'],source=r['source'],spot_id=r['spot_id'],x_px=float(r['x_px']),y_px=float(r['y_px']),branch=b,h=hkl(r,b)[0],k=hkl(r,b)[1],l=hkl(r,b)[2],I=float(r['intensity_counts']),sigma_bg=float(r['sigma_bg_counts']),ambiguity_status=r['ambiguity_status'])
OF='frame filename source spot_id x_px y_px branch h k l I sigma_bg ambiguity_status'.split()
MF='h k l I_mean sigma_bg_mean n_observations n_frames sample_sd empirical_sem I_min I_max n_recovered'.split()
def merge(rows):
    groups=defaultdict(list)
    for r in rows:groups[(r['h'],r['k'],r['l'])].append(r)
    merged=[];num=den=0.
    for h,rs in sorted(groups.items()):
        vals=[r['I'] for r in rs];n=len(vals);mean=statistics.mean(vals);sd=statistics.stdev(vals) if n>1 else None
        if n>1:num+=sum(abs(x-mean) for x in vals);den+=sum(abs(x) for x in vals)
        merged.append(dict(h=h[0],k=h[1],l=h[2],I_mean=mean,sigma_bg_mean=math.hypot(*(r['sigma_bg'] for r in rs))/n,n_observations=n,n_frames=len({r['frame'] for r in rs}),sample_sd=sd,empirical_sem=sd/math.sqrt(n) if sd is not None else None,I_min=min(vals),I_max=max(vals),n_recovered=sum(r['source']=='recovered' for r in rs)))
    return merged,dict(observations=len(rows),frames=len({r['frame'] for r in rows}),unique_hkl=len(merged),repeated_hkl=sum(r['n_frames']>1 for r in merged),mean_multiplicity=len(rows)/len(merged) if merged else None,unscaled_Rmerge_repeat=num/den if den else None,recovered=sum(r['source']=='recovered' for r in rows))
def ascii_hkl(p,rows,merged=False):
    # Free-format 5-column ASCII, not SHELX fixed-width. Empty set is empty file.
    ik,sk=('I_mean','sigma_bg_mean') if merged else ('I','sigma_bg')
    atomic(p,''.join(f"{r['h']} {r['k']} {r['l']} {r[ik]:.10g} {r[sk]:.10g}\n" for r in rows))
def selftest():
    rs=[dict(frame=i,h=2,k=1,l=3,I=v,sigma_bg=3.,source='original') for i,v in enumerate([1250,1380,1270],1)]
    m,s=merge(rs);assert len(m)==1 and m[0]['I_mean']==1300 and abs(m[0]['sigma_bg_mean']-math.sqrt(3))<1e-10
    assert merge([])[1]['unique_hkl']==0
    r=dict(h_A=2,k_A=1,l_A=3,h_B=3,k_B=-1,l_B=2);assert hkl(r,'B')==(hkl(r,'A')[2],-hkl(r,'A')[1],hkl(r,'A')[0])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',default='results');p.add_argument('--allow-partial',action='store_true');p.add_argument('--no-sound',action='store_true');a=p.parse_args();base=Path(a.results);out=base/'step14';out.mkdir(exist_ok=True)
    paths={k:base/v for k,v in dict(intensity='step13/integrated_reflections.csv',summary='step13/intensity_summary.json',manifest='step13/manifest.json',globalcsv='step12/frame_global_ambiguity.csv',globalmanifest='step12/manifest.json',meta='step02/reciprocal_summary.json').items()};hashes={k:sha(v) for k,v in paths.items()};m=json.loads(paths['manifest'].read_text());s=json.loads(paths['summary'].read_text())
    for k,key in [('globalcsv','globalcsv'),('globalmanifest','m12'),('meta','meta')]:
        if m['inputs'][key]!=hashes[k]:raise RuntimeError('Step 13 input changed: '+k)
    if m['settings'].get('allow_partial') and not a.allow_partial:raise RuntimeError('Pilot results: use --allow-partial only for a test')
    selftest();rows=read(paths['intensity']);statuses={int(r['frame']):r['status'] for r in read(paths['globalcsv'])};seen=set();good=[];bad=Counter()
    if len(rows)!=s['observations']:raise RuntimeError('Step 13 observation count mismatch')
    for r in rows:
        f=int(r['frame']);h=hkl(r,'A');b=hkl(r,'B');key=(f,h)
        if key in seen or h==(0,0,0) or b!=(h[2],-h[1],h[0]):raise RuntimeError('Duplicate or invalid HKL: '+str(key))
        seen.add(key)
        if r['ambiguity_status']!=statuses.get(f,'not_evaluable'):raise RuntimeError('Step 12 status mismatch: '+str(f))
        if r['usable']!='1':bad[r['flags']]+=1;continue
        I,sig=float(r['intensity_counts']),float(r['sigma_bg_counts'])
        if not(math.isfinite(I) and math.isfinite(sig) and I>0 and sig>0):raise RuntimeError('Invalid intensity marked usable: '+str(key))
        good.append(r)
    if len(good)!=s['quality_pass']:raise RuntimeError('Step 13 quality count mismatch')
    variants={'local_A':[obs(r,'A') for r in good],'local_B':[obs(r,'B') for r in good],'provisional':[obs(r,r['ambiguity_status'][-1]) for r in good if r['ambiguity_status'] in ('provisional_A','provisional_B')],'unresolved_A':[obs(r,'A') for r in good if r['ambiguity_status'] not in ('provisional_A','provisional_B')],'unresolved_B':[obs(r,'B') for r in good if r['ambiguity_status'] not in ('provisional_A','provisional_B')]}
    summary=dict(input_observations=len(rows),quality_pass=len(good),excluded=len(rows)-len(good),excluded_flags=dict(bad),frame_status_counts=dict(Counter(statuses.values())),usable_observations_by_status=dict(Counter(r['ambiguity_status'] for r in good)),variants={},cell=json.loads(paths['meta'].read_text())['cell'],pilot=bool(m['settings'].get('allow_partial')),warning='Conditional exports, not solved indexing. A/B labels are local; all-A and all-B are related by a global HKL permutation, not independent tests. Provisional labels are not validated assignments. No scale, partiality or dynamical correction; sigma_bg is background-only. Unscaled means are diagnostics.')
    for name,rs in variants.items():
        merged,stats=merge(rs);summary['variants'][name]=stats
        table(out/(name+'_unmerged.csv'),rs,OF);table(out/(name+'_merged.csv'),merged,MF)
        ascii_hkl(out/(name+'_unmerged.hkl'),rs);ascii_hkl(out/(name+'_merged.hkl'),merged,True)
        print(f'{name}: {len(rs)} observations | {len(merged)} unique HKL | {stats["repeated_hkl"]} repeated',flush=True)
    # Paired per-observation ledger retains both labels, even for excluded observations.
    table(out/'all_observations_audit.csv',rows,list(rows[0]))
    table(out/'frame_export_status.csv',[dict(frame=f,status=st,usable=sum(int(r['frame'])==f for r in good)) for f,st in sorted(statuses.items())],['frame','status','usable'])
    atomic(out/'README.txt', '''ED-Refine Step 14 — CONDITIONAL HKL EXPORT\n\nFree-format whitespace .hkl columns: h k l I sigma_bg (no header, no terminator). Not SHELX fixed-width. CSV has provenance and merging diagnostics. No space group, Friedel or metric equivalences applied.\nlocal_A/local_B: all quality-passing observations using local labels; not globally established. Both are related by (h,k,l)->(l,-k,h). Do not combine the two files as separate observations.\nprovisional: only Step 12 provisional_A/B decisions; these are not independently validated. Empty files mean no eligible reflections. unresolved_A/B: paired alternative labels for remaining observations; use audit CSV for per-frame hypotheses.\nMerged files: arithmetic mean of raw background-subtracted counts, no inter-pattern scaling, no outlier clipping, no partiality or dynamical correction. sigma_bg_mean assumes independent background errors only; empirical_sem and sample_sd are separate descriptive diagnostics. Neither is calibrated total intensity uncertainty. Unmerged files preserve one measurement per row.\nNo final structure solution or completeness is claimed. Check ambiguity and scale before using merged intensities for structure solution. Confirm importer format with organizers.\n''')
    dump(out/'hkl_export_summary.json',summary);dump(out/'hkl_export_dashboard.json',dict(summary=summary,preview={n:merge(rs)[0][:100] for n,rs in variants.items()}));dump(out/'manifest.json',dict(version='1.0',inputs=hashes,settings=vars(a)))
    print(json.dumps(summary,indent=2),flush=True)
    if not a.no_sound:sound('success' if variants['provisional'] else 'warning')
if __name__=='__main__':
    try:main()
    except Exception:
        if '--no-sound' not in sys.argv:sound('error')
        raise
