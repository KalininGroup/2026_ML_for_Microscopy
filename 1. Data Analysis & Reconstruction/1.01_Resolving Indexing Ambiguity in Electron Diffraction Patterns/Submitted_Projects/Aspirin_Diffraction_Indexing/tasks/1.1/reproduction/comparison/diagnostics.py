import sys
from inputs import csv, csvout, Path

def run(out):
    rows=list(csv.DictReader((out/'seeds.csv').open()))
    pairs={}
    for s in rows:
        sg=s['space_group'].split()[2]
        aligned={'21/c':'c','21/a':'a'}.get(sg)
        if aligned is None:
            # Pool geometry has 21/m without detectable glide. Retain both outcomes explicitly.
            aligned='a' if s['convention']=='majority' else 'c'
        key=(s['population'],aligned,int(s['seed']))
        row=pairs.setdefault(key,dict(population=key[0],glide_setting=key[1],seed=key[2]))
        arm=s['method']
        row[arm+'_space_group']=s['space_group']
        row[arm+'_convention']=s['convention']
        row[arm+'_complete']=s['complete']
    csvout(out/'paired_by_setting.csv',[pairs[k] for k in sorted(pairs)])

    with (Path(__file__).resolve().parents[1]/'evidence.csv').open() as f:
        ref=list(csv.DictReader(f))
    actual=[pairs[k] for k in sorted(pairs)]
    if len(actual)!=len(ref) or any(str(row[k])!=v for row,expected in zip(actual,ref) for k,v in expected.items()):
        raise SystemExit('Seed decisions changed. Inspect paired_by_setting.csv')
    print('All 64 paired seed rows match.')

if __name__=='__main__': run(Path(sys.argv[1]).resolve())
