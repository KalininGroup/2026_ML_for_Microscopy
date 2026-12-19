"""Pair sensitivity from archived geometrically paired HKL, observed edges and projections."""
import csv,collections,zipfile,json
from pathlib import Path
import numpy as np
D=Path('actual_diagnostic');P=Path('batch21')
with zipfile.ZipFile('inputs/Aspirin_Hackathon_Step02.zip') as z:m=json.loads(z.read('results/step02/reciprocal_summary.json'))
B=np.array(m['reciprocal_basis_columns_A^-1']);cal=float(m['calibration_A^-1_per_px']);T=np.array([[0,0,1],[0,-1,0],[1,0,0]])
fs=list(csv.DictReader((D/'frames.csv').open()));rows=collections.defaultdict(list)
for r in csv.DictReader((D/'step07/orientation_spots.csv').open()):
 if r['B_passes_gate']=='1':rows[r['frame']].append(r)
out=[];summary=[]
for i,f in enumerate(fs,1):
 rr=rows[f['frame']];n=len(rr);h=np.array([[int(r[k+'_A']) for k in 'hkl'] for r in rr]).reshape(-1,3);xy=np.array([[float(r['x_refined_px']),float(r['y_refined_px'])] for r in rr]).reshape(-1,2)
 pred=[np.array([[float(r['pred_'+b+'_x_px']),float(r['pred_'+b+'_y_px'])] for r in rr]).reshape(-1,2) for b in 'AB'];a,b=np.triu_indices(n,1)
 dh=h[a]-h[b];qq=np.linalg.norm(dh@B.T,axis=1)/cal;qt=np.linalg.norm((dh@T.T)@B.T,axis=1)/cal;gap=abs(qq-qt);delta=abs(np.linalg.norm(pred[0][a]-pred[0][b],axis=1)-np.linalg.norm(pred[1][a]-pred[1][b],axis=1));d=np.linalg.norm(xy[a]-xy[b],axis=1);neutral=h[:,0]**2==h[:,2]**2;nn=neutral[a]&neutral[b]
 for j,k,d0,gg,dd,nn0 in zip(a,b,d,gap,delta,nn):
  pa,pb=[float(np.linalg.norm(p[j]-p[k])) for p in pred]
  out.append(dict(frame=i,spot_i=rr[j]['spot_id'],spot_j=rr[k]['spot_id'],hkl_i=' '.join(map(str,h[j])),hkl_j=' '.join(map(str,h[k])),difference_hkl=' '.join(map(str,h[j]-h[k])),distance_observed_px=d0,distance_pred_A_px=pa,distance_pred_B_px=pb,gap_full_3d_px_equiv=gg,gap_projected_px=dd,individual_radial_neutral=int(nn0)))
 summary.append(dict(frame=i,paired_original=n,pair_count=len(a),theoretically_sensitive=int((gap>.001).sum()),neutral_individual_pairs=int(nn.sum()),sensitive_neutral_pairs=int((nn&(gap>.001)).sum()),median_projected_gap_px=float(np.median(delta)) if len(delta) else '',max_projected_gap_px=float(delta.max()) if len(delta) else ''))
for name,data in [('pair_sensitivity.csv',out),('sensitivity_summary.csv',summary)]:
 with (P/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
print('assigned edges',len(out),'sensitive',sum(r['theoretically_sensitive'] for r in summary),'both radially neutral',sum(r['neutral_individual_pairs'] for r in summary),'sensitive neutral',sum(r['sensitive_neutral_pairs'] for r in summary))
