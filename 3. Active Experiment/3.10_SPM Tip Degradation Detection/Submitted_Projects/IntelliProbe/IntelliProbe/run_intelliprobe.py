#!/usr/bin/env python3
"""Run against the organizer's row streamer; never read labels in blind mode."""
# Load the bundled inference modules, independent of the working directory.
import sys as _sys
from pathlib import Path as _Path
_src = str(_Path(__file__).resolve().parent / "src")
if _src not in _sys.path:
    _sys.path.insert(0, _src)

import argparse,csv,json,sys,time,hashlib
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from integrated_detector import Detector as BaselineDetector,load_models,ROOT,BASE_THRESHOLD
from fusion import Detector,load_native,enrich_geometry
from bundle import load,read_manifest,use_cumulative
from integrated_detector import CLASS_NAMES
from export_line_evidence import export_evidence
COLUMNS=['scan_id','file','sha256','degraded','predicted_class','onset_line','p_deg_max','p_class_0','p_class_1','p_class_2','p_class_3','p_class_4']
def restore_checkpoint(partial,side,entries,geometry):
 # Validate the checkpoint against the current manifest before skipping rows.
 if not partial.is_file() or not side.is_dir(): raise SystemExit('Resume requires existing .csv.partial and _lines folder')
 with partial.open(newline='',encoding='utf8') as f:
  reader=csv.DictReader(f)
  if reader.fieldnames!=COLUMNS: raise SystemExit('Checkpoint CSV schema mismatch')
  rows=list(reader)
 if len(rows)>len(entries): raise SystemExit('Checkpoint too long')
 for row,entry in zip(rows,entries):
  if any(str(row[k])!=str(entry[k]) for k in ('scan_id','file','sha256')): raise SystemExit('Checkpoint manifest mismatch: '+row['scan_id'])
  p=side/(row['scan_id']+'.npz')
  with np.load(p,allow_pickle=False) as z:
   if int(z['onset_line'])!=int(row['onset_line']) or int(z['predicted_class'])!=int(row['predicted_class']): raise SystemExit('Checkpoint sidecar mismatch: '+row['scan_id'])
   if bool(z['geometry_full_btr23']) != bool(geometry and int(row['onset_line'])>=0): raise SystemExit('Checkpoint geometry mode mismatch: '+row['scan_id'])
 print(f'Resuming: {len(rows)}/{len(entries)} saved scans verified',flush=True)
 return rows

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--challenge',type=Path,required=True,help='Organizer package root with code/evaluation')
 p.add_argument('--manifest',type=Path,help='Explicit organizer scan manifest; defaults to blind_test or gated/val')
 p.add_argument('--scans',type=Path,help='Explicit organizer scan directory; defaults to manifest parent')
 p.add_argument('--out',type=Path,default=Path('predictions.csv'))
 p.add_argument('--practice',action='store_true');p.add_argument('--limit',type=int,default=0)
 p.add_argument('--check-only',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--skip-evidence',action='store_true',help='Do not export supplemental human-readable evidence (NPZ still saved)')
 g=p.add_mutually_exclusive_group();g.add_argument("--cumulative",action="store_true",help="Try the new causal weak-change gate");g.add_argument("--frozen-alarm",action="store_true",help="Run the original validated alarm")
 a=p.parse_args()
 cumulative=(a.cumulative or use_cumulative()) and not a.frozen_alarm
 if a.limit and not a.practice:p.error('--limit only permitted for labelled practice')
 if a.limit<0:p.error('Invalid limit')
 a.challenge=a.challenge.expanduser().resolve()
 with threadpool_limits(limits=1):
  models,native=load()
  if a.check_only:print('Frozen weights preflight passed.');return
  sys.path.insert(0,str(a.challenge/'code'));from evaluation.row_container import open_rows
  manifest_path=a.manifest or a.challenge/('data/gated/val/manifest.json' if a.practice else 'data/blind_test/manifest.json')
  folder=a.scans or manifest_path.parent
  manifest=json.loads(manifest_path.read_text());assert len(manifest)==50 and len({v['scan_id'] for v in manifest})==50,'Expected 50 unique manifest scans'
  entries=manifest[:a.limit] if a.limit else manifest
  if a.out.exists():raise SystemExit('Output already exists; choose a new --out path')
  a.out.parent.mkdir(parents=True,exist_ok=True);side=a.out.parent/(a.out.stem+'_lines');partial=a.out.with_suffix(a.out.suffix+'.partial');start=time.monotonic()
  identity=dict(geometry=True,cumulative=cumulative,model_manifest=hashlib.sha256((ROOT/'models'/'model_manifest.json').read_bytes()).hexdigest())
  marker=side/'run_identity.json'
  if a.resume and (not marker.is_file() or json.loads(marker.read_text())!=identity):raise SystemExit('Resume requires same native weights and geometry option')
  if a.resume:rows=restore_checkpoint(partial,side,entries,True)
  else:
   if partial.exists():raise SystemExit('Existing checkpoint; use --resume or new --out')
   side.mkdir(exist_ok=False);marker.write_text(json.dumps(identity));rows=[]
  for entry in entries[len(rows):]:
   with open_rows(folder/entry['file'],entry,master=None) as stream:
    det=Detector(dict(stream.info),models,True,native,cumulative=cumulative);scores=[]
    for _ in range(stream.shape[0]):
     y,t,r=stream.next_line();s,q=stream.submit(y,det.step(y,t,r));scores.append(s)
   out=det.finalize();alarm=int(out['onset_line']);q=out['final_probability'];scores=np.asarray(scores);hit=np.flatnonzero(scores>=BASE_THRESHOLD);assert (int(hit[0]) if len(hit) else -1)==alarm,'Organizer returned scores differ from alarm rule';assert np.isfinite(q).all() and abs(q.sum()-1)<1e-4
   row=dict(scan_id=entry['scan_id'],file=entry['file'],sha256=entry['sha256'],degraded=int(alarm>=0),predicted_class=int(out['predicted_class']),onset_line=alarm,p_deg_max=f'{scores.max():.9f}',**{f'p_class_{k}':f'{q[k]:.9f}' for k in range(5)});out['predicted_class_name']=np.array(CLASS_NAMES[int(out['predicted_class'])]);np.savez_compressed(side/(entry['scan_id']+'.npz'),**out);rows.append(row)
   tmp=partial.with_suffix(partial.suffix+'.tmp')
   with tmp.open('w',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=COLUMNS);w.writeheader();w.writerows(rows)
   tmp.replace(partial)
   print(f'{len(rows)}/{len(entries)} {entry["scan_id"]} class={CLASS_NAMES[row["predicted_class"]]} alarm={alarm}; elapsed={time.monotonic()-start:.1f}s',flush=True)
  partial.replace(a.out);print('Wrote',a.out,'PRACTICE ONLY' if a.practice else 'BLIND',flush=True)
  if not a.skip_evidence:export_evidence(side,a.out.parent/(a.out.stem+'_evidence'))
if __name__=='__main__':main()
