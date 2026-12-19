"""Authorized first-field array only. One mode and one fit per invocation."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var]='1'
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from tracker import fit
from measure import export

FIELD='93d1a62530748fad859945af074c3600e7bbf9000d5ec53295fa93f1d04f4369'

def load(path):
    if not path.is_file():
        raise ValueError("A regular first-field array is required")
    if path.name!='field.npy' or hashlib.sha256(path.read_bytes()).hexdigest()!=FIELD:
        raise ValueError('Expected verified first-field field.npy')
    return np.load(path,mmap_mode='r',allow_pickle=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--mode',choices=('medoid','auto','calibrated','bounded'),required=True)
    parser.add_argument('--omit-t',type=int,choices=(3,4,5,14,25),default=None)
    args=parser.parse_args()
    if not __debug__:
        parser.error('Enable assertions')
    if args.omit_t in (4,14) and args.mode=='auto':
        parser.error('No saved auto comparison for this omission')
    field=load(args.source.resolve())
    assert field.shape==(82,8,256,256) and field.dtype==np.float32
    ids=np.array([i for i in range(24,106) if (i-24)//2!=args.omit_t])
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    pred=fit(field[ids-24,6],ids,args.mode)
    rows=export(out,field,ids,pred)
    report=dict(mode=args.mode,omitted_t=args.omit_t,reference=int(pred['ref']),
                anchors=pred['anchors'].tolist(),track_coverage={})
    for k in range(pred['pos'].shape[1]):
        group=[r for r in rows if r['track']==k and r['direction']=='trace']
        report['track_coverage'][k]=dict(settings=len(group),localized=sum(r['localized'] for r in group),
                                      measured=sum(r['usable'] for r in group))
    (out/'coverage.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))

if __name__=='__main__':
    main()
