"""Exercise both the official baseline and the paired audit on ten bundled images.
Francisco Angulo de Lafuente / Agnuxo1Lab · MIT
"""
import bootstrap_paths
from pathlib import Path
import argparse,csv,json,math,hashlib,shutil
from atoms_challenge.run import run_baselines,evaluate
from study.pipeline import audit_source, run_stage
from study.paired import compare
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def demo(data,out):
    if out.exists() and any(out.iterdir()):raise FileExistsError('Use a new empty --out directory.')
    out.mkdir(exist_ok=True,parents=True)
    audit_source()
    compare(data,out/'pairs')
    report=read(out/'pairs/summary.json')
    ref=read(bootstrap_paths.ROOT/'results/pairs/summary.json')
    def equal(a,b):
        if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
        if isinstance(a,list):return len(a)==len(b) and all(equal(s,t) for s,t in zip(a,b))
        if isinstance(a,float):return math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-10)
        return a==b
    assert equal(report,ref)
    print('Verified',report['references'],'reference IDs,',report['both'],'common,',report['raw_only'],'raw only,',report['gaussian_only'],'smoothed only,',report['neither'],'neither.')
    base=run_baselines(data,out/'baseline',split='test',tolerance=2.,sigma=1.,min_distance=4,threshold=.25)
    for k in ('raw','gaussian'):
        run=evaluate(data,out/'baseline'/'predictions.csv',out/('rescored-'+k),split='test',tolerance=2.,method=k)
        assert base['methods'][k]==run['methods'][k]
        retained=report[k]
        m=base['methods'][k]['all_images']
        assert all(m[key]==retained[key] for key in m)
        assert base['methods'][k]['selective']==retained['selective']
        print(k,'F1 %.6f | matched mean %.6f px | median %.6f px | failures %d'%
                    (m['f1'],m['mean_error_px'],retained['median_error_px'],retained['failures']))
    print('Exact official CSV replay for both methods.')
    if data.name!='experimental':raise ValueError('The last component of --data must be experimental.')
    published=bootstrap_paths.ROOT/'results'
    (out/'pilot').mkdir()
    for name in ('readout.json','run.json'):
        shutil.copyfile(published/'pilot'/name,out/'pilot'/name)
    run_stage('experimental',data.parent,out)
    orig=read(published/'experimental'/'analysis.json')
    fresh=read(out/'experimental'/'analysis.json')
    for record in (orig,fresh):
        for scores in record['methods'].values():scores.pop('timing_ms')
    assert equal(orig,fresh)
    got=read(out/'experimental'/'csv_checks.json')
    expect=read(published/'experimental'/'csv_checks.json')
    print('All five fixed rankings reproduced the archived numerical metrics.')
    print('Identical prediction file hashes',sum(got[k]['sha256']==v['sha256'] for k,v in expect.items()),'of',len(expect))
    print('No refitting and no services. See',out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',default=Path('demo/experimental'),type=Path)
    p.add_argument('--out',default=Path('reproduction/smoke'),type=Path)
    a=p.parse_args()
    demo(a.data,a.out)
