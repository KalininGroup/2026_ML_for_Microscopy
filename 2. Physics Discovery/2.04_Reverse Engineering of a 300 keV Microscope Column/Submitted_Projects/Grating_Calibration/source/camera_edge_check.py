"""Camera-only clipping diagnostic; never rejects frames or changes a fit."""
import argparse
import json
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True);a=p.parse_args()
    run=Path(a.run_dir);destination=run/'camera-edge-diagnostic.json'
    if destination.exists():raise FileExistsError('Refusing to overwrite diagnostic')
    audit=json.loads((run/'features/frames/acquisitions.json').read_text());rows=[]
    for record in audit['all_records']:
        if not record['label'].startswith('tilt-'):continue
        with np.load(run/'features/frames'/record['frame']) as q:image=q['image']
        total=int(image.sum(dtype=np.uint64));inner=int(image[16:-16,16:-16].sum(dtype=np.uint64))
        rows.append(dict(label=record['label'],counts=total,edge_fraction=(total-inner)/total))
    collection=json.loads((run/'features/collection.json').read_text())
    out=dict(seed_label=collection['seed_label'],camera_only=True,edge_width_px=16,tilt_frames=len(rows),
        max_edge_fraction=max(v['edge_fraction'] for v in rows),minimum_total_counts=min(v['counts'] for v in rows),
        frames=rows,excluded_frames=0)
    destination.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))

if __name__=='__main__':main()
