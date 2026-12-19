"""Independent CSV verifier. Read only the released development answer key."""
import csv,json,math,os,runpy,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1]
def rows(path):
    with path.open() as f:
        records=list(csv.DictReader(f)); index={r['id']:r for r in records}
        assert len(records)==len(index)
        return index
def verify(arm):
    labels=rows(R/'data/pseudo/dev/answers.csv')
    filename={'full':'dev_uncertainty.csv','replay':'replay_dev.csv'}.get(arm,f'dev_{arm}.csv')
    preds=rows(R/'results'/filename)
    assert preds.keys()==labels.keys() and len(labels)==60
    if arm in ('starter', 'fixed', 'full'):
        with (R/'evidence.csv').open() as f:
            for (case, label), saved in zip(labels.items(), csv.DictReader(f), strict=True):
                if saved['level'] != label['level']:
                    raise ValueError(f'Level mismatch for {case}')
                for k in ('theta', 'eps', 'w0w1'):
                    error = abs(float(preds[case][k]) - float(label[k]))
                    if round(error, 8) != float(saved[arm + '_' + k]):
                        raise ValueError(f'{arm} {k} error differs for {case}')
    result={}
    for level in ['easy','medium','hard']:
        diffs=[[abs(float(preds[i][k])-float(r[k])) for k in ['theta','eps','w0w1']] for i,r in labels.items() if r['level']==level]
        assert len(diffs)==20
        result[level]={'exact':sum(max(d)<1e-6 for d in diffs),'near':sum(t<=.021 and e<=1.0001 and w<1e-6 for t,e,w in diffs)}
    weighted=sum((i+1)*result[l]['near'] for i,l in enumerate(['easy','medium','hard']))
    return dict(score=weighted/120,weighted=weighted,exact=sum(r['exact'] for r in result.values()),by_level=result)
if __name__=='__main__':
    arm=sys.argv[1] if len(sys.argv)>1 else runpy.run_path(os.environ['HILLCLIMB_SOLUTION'])['arm']
    out=verify(arm);print(json.dumps(out))
    if 'HILLCLIMB_RESULT' in os.environ:
        Path(os.environ['HILLCLIMB_RESULT']).write_text(json.dumps({k:v for k,v in out.items() if k!='by_level'}))
