from prefix import *
from concurrent.futures import ProcessPoolExecutor
def fold_task(f):
    from models import cached
    clf,metadata=cached(f)
    rows=[]
    for v in f['val']:
        assert v not in f['train']
        for k in (325,326,327):
            rows.extend(evaluate(v,k,'date',clf))
    path=D/'prefix'/str(f['fold'])
    with path.with_suffix('.csv').open('x',newline='')as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    path.with_suffix('.json').write_text(json.dumps(metadata,indent=2))
    return metadata['fold'],len(rows)
if __name__=='__main__':
    (D/'prefix').mkdir()
    with ProcessPoolExecutor(3)as p:
        for report in p.map(fold_task,groups()['date']):print(report,flush=True)
    import pandas as pd
    allrows=pd.concat([pd.read_csv(x) for x in (D/'prefix').glob('*.csv')])
    t=allrows.groupby('arm')[['exact','strict','cost','by20','saved','exit']].mean()
    t=t.join(allrows.groupby('arm')[['halt','correct','spoiled','rescued']].sum())
    t.to_csv(D/'prefix.csv')
    print(t.round(5).to_string())

