#!/usr/bin/env python3
"""Offline regression checks using one drawing, a constant field and hand-worked examples."""
import csv,hashlib,json,sys,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import benchmark as b
import grouped_metrics as stats
from fixed_readers import Readers
from types import SimpleNamespace
import numpy as np
from PIL import Image


def rejects(fn):
    try:fn()
    except (ValueError,FileExistsError):return
    raise AssertionError("invalid input accepted")


def rows(f):
    with f.open() as stream:return list(csv.DictReader(stream))


def main(root):
    contract=root/'historical.csv'
    # Numeric split fixture. No external data, preparation tools or real labels.
    roles = ['train']*48 + ['monitor']*17 + ['calibration']*9 + ['excluded']*12 + ['evaluation']*21
    with contract.open('x',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(b.HEADER)
        for k,role in enumerate(roles,1):
            writer.writerow([k,f'field{k}',role,f'image{k}.png',f'label{k}.txt'])
    groups,counts,_=b.parse_manifest(contract)
    assert counts==dict(train=48,monitor=17,calibration=9,excluded=12,evaluation=21)
    assert [q['field_id'] for q in groups]==list(range(87,108))
    trial=root/'trial.csv'
    header=','.join(b.HEADER)+'\n'
    for fail in ('1,t,train,,\n2,t,evaluation,x,y','1,a,evaluation,x,y\n1,b,evaluation,z,t',
                 '1,a,evaluation,x,y\n2,b,evaluation,x,t','1,a,evaluation,x,','1,a,train,,'):
        trial.write_text(header+fail+'\n')
        rejects(lambda:b.parse_manifest(trial))
    print("ID groups, split roles, duplicated paths and missing references checked")

    b.manifest_template(root)
    field=np.load(root/'example.npy',allow_pickle=False)
    assert field.max()<256 and np.equal(field,field.astype('u1')).all()
    Image.fromarray(field.astype('u1')).save(root/'field.png')
    Image.fromarray(np.zeros_like(field,dtype='u1')).save(root/'flat.png')
    (root/'empty.txt').touch()
    trial.write_text(header+'1,session,evaluation,field.png,example.txt\n2,session,evaluation,flat.png,empty.txt\n3,history,train,does-not-exist,unused\n')
    args=SimpleNamespace(out=root/'report',mode='evaluate',manifest=trial,private_cnn=None,
        review_ms=2,false_ms=7,miss_ms=11,withdraw_ms=43)
    b.run(args)
    out=args.out
    b.verify(out/'inference.sha256')
    b.verify(out/'results.sha256')
    log=[json.loads(x) for x in (out/'predictions.jsonl').read_text().splitlines()]
    assert len(log)==20 and len(rows(out/'summary.csv'))==90
    assert all(p['direct']['geometry']==p['completed']['geometry'] for p in log)
    assert all(a['support_sha256']==b1['support_sha256'] for a,b1 in zip(log[::2],log[1::2]))
    assert all(q['first']!=v['first'] for q,v in zip(log[::2],log[1::2]))
    positive=[q for q in log if q['field_id']==1 and q['stress']=='clean']
    assert [q['direct']['flags'] for q in positive]==[93,97,97,97,97]
    assert [q['completed']['flags'] for q in positive]==[96,97,97,98,97]
    assert [q['positions'] for q in positive]==[104858,157286,183501,209715,262144]
    for r in positive:
        m=b.compare.prescribed(r['fraction'],1)
        assert hashlib.sha256(field[m].tobytes()).hexdigest()==r['observed_sha256']
    views=rows(out/'views.csv')
    assert len(views)==2*5*2*2*3
    for r in views:
        assert int(r['hits'])+int(r['false_calls'])==int(r['calls'])
        assert int(r['hits'])+int(r['misses'])==int(r['truth'])
        extra=2*int(r['calls'])+7*int(r['false_calls'])+11*int(r['misses'])+43*int(r['withheld'])
        assert abs(float(r['priced_ms'])-float(r['compute_ms'])-extra)<1e-8
        if r['field_id']=='2':assert r['status']=='withheld' and int(r['unresolved_blank'])==1
        elif r['rule'].startswith('top'):assert int(r['calls'])==int(r['rule'][3:])
    for q in rows(out/'groups.csv'):
        assert q['fields']=='2' and q['blank_incident_either']=='1' and q['withdrawn_either']=='1'
    for q in rows(out/'paired.csv'):
        assert q['groups']=='1' and not q['f1_low'] and not q['f1_high']
    print("Exact physical counts, input fingerprints, repeated stresses, review costs and withdrawal accounting passed")
    rejects(lambda:b.run(args))
    with (out/'predictions.jsonl').open('a') as f:f.write('changed')
    rejects(lambda:b.verify(out/'inference.sha256'))
    # Duplicate-pixel check does not inspect labels or invoke a second analysis.
    duplicate=root/'duplicate'
    duplicate.mkdir()
    trial.write_text(header+'2,s,evaluation,flat.png,empty.txt\n3,s,evaluation,flat.png,empty.txt\n'.replace('3,s,evaluation,flat.png','3,s,evaluation,flat2.png'))
    (root/'flat2.png').write_bytes((root/'flat.png').read_bytes())
    rejects(lambda:b.predict(b.parse_manifest(trial)[0],Readers(),duplicate))
    assert not (duplicate/'inference.sha256').exists()
    print("Exclusive output, changed seal and duplicate raster detected")

    # Four observations belong to only two groups, with opposite signed effects.
    artificial=[]
    for g in ('a','b'):
        for _ in range(2):
            for arm in ('direct','completed'):
                win=int((g=='a')==(arm=='direct'))
                artificial.append(dict(group=g,arm=arm,hits=win,calls=1,truth=1))
    assert stats.bootstrap(artificial)==(-1.,1.,10000)
    for row in artificial:row.update(hits=0,calls=0,truth=0)
    assert stats.bootstrap(artificial)==(None,None,0)
    match=b.compare.metrics([dict(x_px=3.,y_px=0.),dict(x_px=5.,y_px=0.)],np.array([[4.,0.],[0.,0.]]))
    assert match['hits']==2 and match['mean_error_px']==2
    print("Paired whole-group resampling, undefined F1, maximum-cardinality matching and localization checked")
    print("PASS")


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as temp:
        main(Path(temp))
