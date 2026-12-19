#!/usr/bin/env python3
"""Summarize the saved one-shot final per-map results with row-block intervals."""
import json,numpy as np
from pathlib import Path
R=Path(__file__).resolve().parent
maps=json.loads((R/'per_map_final.json').read_text());cfg=json.loads((R/'config.json').read_text());name=cfg['candidate']
valid=[m for m in maps if 'failure' not in m]
rows=[]
for m in valid:
 raw=m['raw_steep_nm'];cand=m['methods'][name]['steep_nm'];v3=m['methods']['physics_v3']['steep_nm'];ctr=m['controls']
 rows.append({'map':m['map'],'material':m['material'],'raw_steep_nm':raw,'candidate_steep_nm':cand,'v3_steep_nm':v3,'gain_pct':100*(raw-cand)/raw,'better_than_raw':cand<raw,'better_than_v3':cand<v3,'wrong_sign_worse':ctr['wrong_sign_steep_nm']>cand,'shuffle_lost_half_gain':ctr['shuffle_steep_nm']>=cand+max((raw-cand)/2,0),'step_retention':ctr['step_retention'],'roughness_retention':ctr['roughness_retention'],'feedback_abs_fell':abs(m['methods'][name]['feedback_rho'])<abs(m['raw_feedback_rho'])})
rng=np.random.default_rng(1152026);bs=[]
for rep in range(3000):
 gains=[]
 for m in valid:
  vals=np.array([[r['raw'],r['candidate']] for r in m['rows'] if r['raw'] is not None and r['candidate'] is not None])
  n=len(vals);length=min(8,n);nblocks=int(np.ceil(n/length));starts=rng.integers(0,n-length+1,size=nblocks);ix=np.concatenate([np.arange(s,s+length) for s in starts])[:n];v=vals[ix]
  gains.append(100*(np.median(v[:,0])-np.median(v[:,1]))/np.median(v[:,0]))
 bs.append(np.mean(gains))
counts={'maps':len(maps),'successful_maps':len(valid),'improved_raw':sum(r['better_than_raw'] for r in rows),'improved_v3':sum(r['better_than_v3'] for r in rows),'wrong_sign_worse':sum(r['wrong_sign_worse'] for r in rows),'shuffle_lost_half_gain':sum(r['shuffle_lost_half_gain'] for r in rows),'feedback_abs_fell':sum(r['feedback_abs_fell'] for r in rows),'all_score_worsened_gt5pct':sum(m['methods'][name]['all_nm']>1.05*m['raw_all_nm'] for m in valid),'step_kept_80pct':sum(r['step_retention']>=.8 for r in rows),'roughness_kept_80pct':sum(r['roughness_retention']>=.8 for r in rows),'uncertainty_rejection_improves':sum(m['uncertainty_kept']['0.5']<m['uncertainty_kept']['1'] for m in valid)}
out={'candidate':name,'map_results':rows,'counts':counts,'mean_map_gain_pct':float(np.mean([r['gain_pct'] for r in rows])),'row_block_bootstrap_mean_gain_pct_95ci':[float(x) for x in np.percentile(bs,[2.5,97.5])],'bootstrap_note':'Within-map 8 sampled-row blocks; repeated scans of one film remain dependent; interval does not measure between-film generalization.','failures':[m for m in maps if 'failure' in m]}
(R/'FINAL_SUMMARY.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
