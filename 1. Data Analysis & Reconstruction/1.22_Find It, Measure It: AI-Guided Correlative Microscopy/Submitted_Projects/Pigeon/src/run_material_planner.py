"""Run native-channel transfer previews on the four non-brass fields."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from afmflow.config import FIELDS
from afmflow.io import load, resolve_base
from afmflow.material_planner import POLICIES, score_channels, rank_regions, quality_notes

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def json_safe(v):
    if isinstance(v,np.generic): v=v.item()
    if isinstance(v,float) and not np.isfinite(v): return None
    return v

def run_field(field, root, baseline, out, budget, half_width):
    policy=POLICIES[field]; cfg=FIELDS[field]
    base=resolve_base(root,cfg['base'])
    sp=baseline/field/'summary_all_fields.csv'
    df=pd.read_csv(sp); hit=df[df['field']==field]
    if len(hit)!=1: raise ValueError(f'{sp}: expected exactly one matching field')
    summary={k:json_safe(v) for k,v in hit.iloc[0].to_dict().items()}
    quality, warning=quality_notes(field,summary)
    maps={}; grids={}; hashes={str(sp):digest(sp)}; files={}; metadata_units={}
    for name in policy.channels:
        matches=[ch for ch in cfg['material'] if ch['name']==name]
        if len(matches)!=1 or 'path' not in matches[0]: raise ValueError(f'No unique native source for {name}')
        p=base/matches[0]['path']; a,g,meta=load(p)
        maps[name]=a; grids[name]=g; files[name]=str(p); hashes[str(p)]=digest(p)
        side=p.with_suffix('.json')
        if side.exists(): hashes[str(side)]=digest(side)
        metadata_units[name]=str(meta.get('units') or meta.get('signal_units') or 'unspecified')
    score,ranks=score_channels(policy,maps,grids)
    h=half_width if half_width is not None else max(1,round(min(score.shape)*.02))
    plan,eligible=rank_regions(score,budget,h)
    anchor=policy.channels[0]; g=grids[anchor]
    plan.insert(0,'field',field)
    plan['goal']=policy.goal
    plan['coordinate_frame']='native '+anchor+' array; x=column, y=row, zero-based'
    plan['supporting_channels']=' + '.join(policy.channels)
    plan['first_measurement']=policy.action; plan['conditional_followup']=policy.followup
    plan['registration_gate']=quality; plan['stage_commands_allowed']=False
    plan['evidence_status']='relative native-map contrast; human review only'
    plan.to_csv(out/'measurement_plan.csv',index=False)
    np.savez_compressed(out/'native_score.npz',score=score,**{f'channel_{i}':ranks[n] for i,n in enumerate(policy.channels)})
    fig,axes=plt.subplots(1,len(policy.channels)+1,figsize=(5*(len(policy.channels)+1),5),squeeze=False,layout='constrained')
    for ax,n in zip(axes[0],policy.channels):
        a=maps[n]; finite=a[np.isfinite(a)]; lo,hi=np.percentile(finite,[1,99]);
        ax.imshow(a,cmap='gray',origin='upper',vmin=lo,vmax=hi);ax.set_title(n+' (native signal)')
    ax=axes[0,-1]; im=ax.imshow(score,cmap='viridis',vmin=0,vmax=1,origin='upper');ax.set_title('Relative selection score')
    fig.colorbar(im,ax=ax,shrink=.75,label='Percentile-based score (not probability)')
    for ax in axes[0]:
        for r in plan.itertuples():
            ax.add_patch(Rectangle((r.x_native_px-h-.5,r.y_native_px-h-.5),2*h+1,2*h+1,fill=False,edgecolor='cyan',linewidth=1.5))
            ax.text(r.x_native_px,r.y_native_px,str(r.priority),color='white',ha='center',va='center',fontsize=10,bbox={'facecolor':'black','alpha':.6,'pad':1})
        ax.set_xlabel('Native column (px)');ax.set_ylabel('Native row (px)')
    fig.suptitle(f'PIGEON | {field} | {policy.goal}\n{quality} — native pixels only; no stage moves',fontsize=12)
    fig.savefig(out/'measurement_plan.png',dpi=150);plt.close(fig)
    manifest=dict(field=field,goal=policy.goal,status='HUMAN REVIEW ONLY',registration_gate=quality,warning=warning,
                  upstream_registration_flag=summary.get('registration_flag'),upstream_candidate_count=summary.get('n_candidates'),
                  requested_budget=budget,selected=len(plan),unfilled=budget-len(plan),eligible_centers=eligible,
                  half_width_px=h,min_finite_coverage=.8,source_files=files,source_signal_units=metadata_units,
                  native_grids={n:(grids[n].as_dict() if grids[n] is not None else None) for n in policy.channels},
                  native_grid_status='stored metadata only; not independently verified',score_method=policy.method,
                  input_sha256=hashes,plan_sha256=digest(out/'measurement_plan.csv'),
                  limitations=['No prospective or independent validation.','No instrument commands or physical stage target coordinates.',
                               'Equal-size ROI budget within a field, not equal dose/time across fields.',
                               'FIRE gradient and EDS intensity ranks are relative signals, not material labels or concentrations.',
                               'Joint map ranking requires matching documented native grids; metadata agreement does not prove physical alignment.',
                               'Brass supervised model not transferred; this is a native-channel heuristic adapter.'])
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))
    print(f'{field}: {len(plan)}/{budget} ROIs; {eligible} eligible; {quality}')
    return manifest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--baseline',type=Path,default=Path('results/transfer_baseline'))
    p.add_argument('--field',choices=['all',*POLICIES],default='all');p.add_argument('--budget',type=int,default=5)
    p.add_argument('--half-width',type=int);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.budget<1 or (a.half_width is not None and a.half_width<1): p.error('Positive budget and half-width required')
    a.out.mkdir(parents=True,exist_ok=False)
    results=[]
    for field in (POLICIES if a.field=='all' else [a.field]):
        od=a.out/field;od.mkdir()
        try: results.append(run_field(field,a.root,a.baseline,od,a.budget,a.half_width))
        except (ValueError,FileNotFoundError,KeyError) as e:
            m={'field':field,'status':'BLOCKED','reason':str(e),'selected':0,'stage_commands_allowed':False}
            (od/'manifest.json').write_text(json.dumps(m,indent=2));results.append(m);print(f'{field}: BLOCKED: {e}')
    (a.out/'transfer_manifest.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    if any(r['status']=='BLOCKED' for r in results): raise SystemExit(2)
if __name__=='__main__': main()
