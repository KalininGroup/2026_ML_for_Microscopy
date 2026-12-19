"""Combine complete template blocks with one separately generated, fixed reference block.

Different working reference lists must never change the sample size, interpretation
or templates of a primary test. This assembly is a consistency check as well as a
repackaging step. It discards incidental reference draws attached to legacy
template blocks, preserves every grid record in order and never filters on a score.
"""
from pathlib import Path
import argparse,collections,hashlib,itertools,json

DOSES={'in-library':[0.],'escale':[1.05,1.1,1.2,1.4],'phasym':[.05,.1,.2,.4],
       'nuwarp':[.02,.04,.08,.12],'sideweight':[.5,1.,2.,4.]}
REFS=['offgrid:ipt_105_55_08_operator','offgrid:ipt_105_60_08','offgrid-total:ipt_105_60_08',
      'offgrid:ipt_103_60_80','offgrid:ipt_105_60_85','offgrid:ipt_107_60_80',
      'qmc-plain','qmc-strain0.15-relaxed']

def write(f,d):f.write_text(json.dumps(d,sort_keys=False,allow_nan=False)+'\n')

def main():
    parser=argparse.ArgumentParser()
    for k in ('grid','reference','out'):parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--fov',type=int,choices=[0,3],required=True)
    args=parser.parse_args()
    assert args.out.resolve() not in (args.grid.resolve(),args.reference.resolve())
    args.out.mkdir(exist_ok=True,parents=True)
    e=args.fov;noise=[1.,2.] if e==0 else [1.]
    stem=f'confirm_fov{e}_part'
    ref=json.loads((args.reference/(stem+'0of1.json')).read_text())
    assert [r[0] for r in ref['refs']]==REFS
    expected=[(k,d,n,j) for k,levels in DOSES.items() for d in levels for n in noise for j in range(86)]
    reference_keys=[(r['family'],r['noise'],r['replicate']) for r in ref['records']]
    assert sorted(reference_keys)==sorted(itertools.product(REFS,noise,range(6)))
    assert all(r['kind']=='ref' for r in ref['records'])
    found=[];dropped=0;digest=hashlib.sha256();parts=[]
    for f in sorted(args.grid.glob(stem+'*of*.json')):
        block=json.loads(f.read_text())
        for key in ('panel','phase','seed','loco_floor','folds','search'):assert block[key]==ref[key],key
        assert block['phase']=='confirm' and block['seed']==20261702
        assert block['n_maps']==len(block['records'])
        grid=[r for r in block['records'] if r['kind']=='grid']
        assert grid
        for r in grid:
            found.append((r['family'],r['dose'],r['noise'],r['template']))
            digest.update(json.dumps(r,sort_keys=True,allow_nan=False).encode())
        dropped+=len(block['records'])-len(grid)
        block['timing']['timed_maps_including_incidental_references']=len(block['records'])
        block.update(records=grid,n_maps=len(grid),refs=[])
        parts.append((f.name,block))
    assert sorted(found)==sorted(expected), 'Missing or repeated template cells'
    assert len(set(found))==len(found)
    for name,obj in parts:write(args.out/name,obj)
    write(args.out/(stem+'reference.json'),ref)
    provenance=dict(fov=e,phase='confirm',n_grid=len(found),grid_record_sha256=digest.hexdigest(),
              exclusions_grid=0,incidental_reference_records_discarded=dropped,
              balanced_reference_records=len(reference_keys),expected_per_reference=6*len(noise),
              reference_sets=REFS,distinct_IPT_solutions=5,ct_qmc_references=2,
              note='The 1.05, 6, 0.8 solution supplies two projections of the same solved spectrum.')
    write(args.out/('assembly_fov%d.json'%e),provenance)
    print(json.dumps(provenance))

if __name__=='__main__':main()
