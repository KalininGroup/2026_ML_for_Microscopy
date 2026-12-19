"""Verify numerical summaries solely from the public-safe tables. Requires NumPy and SciPy."""
from pathlib import Path
import csv,math,hashlib
from intervals import intervals
from judge import ratios
base=Path(__file__).resolve().parent
def read(name):
    with (base/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
def close(s,x):
    if x is None: return s==''
    return math.isclose(float(s),x,rel_tol=0,abs_tol=1.e-12)
def total(rows):
    out={k:sum(int(r[k]) for r in rows) for k in rows[0] if k not in ('group','method','kind','sites')}
    return {**out,**ratios(out)}
def main():
    for source in read('sources'):
        method = source['method'].removesuffix('_sweeps')
        root = base.parent.parent if method in ('tracking', 'discovery') else base.parent
        path = root / method / source['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == source['sha256'], path
    print("All frozen predictor and weight hashes agree.")
    rows=read('movies')
    for row in rows:
        for k in row:
            if k not in ('method','kind'): row[k]=int(row[k])
    ci=read('intervals')
    audit=read('audit')
    checked=0
    for table in ('aggregate','opposite','breakdown'):
        for sums in read(table):
            method=sums['method']
            selected=[r for r in rows if r['method']==method]
            if table=='opposite': selected=[r for r in selected if r['kind']=='sweeps']
            if table=='breakdown': selected=[r for r in selected if r['kind']==sums['kind']]
            calc=total(selected)
            assert all(close(sums[k],v) for k,v in calc.items()),(table,method)
            checked+=1
            if table=='breakdown':continue
            if table=='aggregate' or method=='geometry_sweeps':
                a=next(x for x in audit if x['method']==method)
                assert close(a['pair_f1'],calc['f1']) and int(a['exact_hits'])==calc['hit']
            scope='ranked' if table=='aggregate' else 'opposite'
            prior=[r for r in rows if r['method']=='tracking' and (table=='aggregate' or r['kind']=='sweeps')]
            assert close(sums['delta'],calc['f1']-total(prior)['f1'])
            if table=='aggregate':
                gate=calc['f1']>=.981 and calc['retention']>=.95 and calc['false_join']<.05
                assert str(gate)==sums['joint_gate']
            expected=intervals(selected,prior)
            if method=='geometry_sweeps':
                standard=[r for r in rows if r['method']=='geometry' and r['kind']=='sweeps']
                if standard: expected['delta_vs_geometry']=intervals(selected,standard)['delta']
            for metric,vals in expected.items():
                target=next(q for q in ci if q['method']==method and q['scope']==scope and q['metric']==metric)
                assert all(close(target[k],v) for k,v in vals.items())
    print(f'{checked} summary rows and grouped intervals agree with the anonymized movie counts.')
if __name__=='__main__':main()
