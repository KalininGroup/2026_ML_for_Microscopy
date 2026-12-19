"""Independent, label-free entry point tests. Francisco Angulo de Lafuente / Agnuxo1Lab · MIT."""
from pathlib import Path
import bootstrap_paths
from tools.measure import measure,image_only,save,SAMPLE,ROOT
from study.pipeline import audit_source
import csv, json, numpy as np, pytest
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def test_empty_has_a_contract_row(tmp_path):
    info=save(np.zeros((14,16)),'flat',tmp_path/'flat')
    assert info['detections']==info['aligned']==info['smoothed_detections']==0
    assert info['mean_displacement_px'] is None
    for name in ('starter','patch','pixelflow','gaussian'):
        r=read(tmp_path/'flat'/(name+'.csv'))
        assert len(r)==1 and r[0]['x']==r[0]['y']=='' and float(r[0]['image_confidence'])==0.
    assert read(tmp_path/'flat'/'changes.csv')==[]

@pytest.mark.parametrize('bad',[np.array([2,4]),np.ones((4,4,3)),np.array([[np.inf]]),np.empty((0,5))])
def test_invalid_image(tmp_path,bad):
    np.save(tmp_path/'bad.npy',bad)
    with pytest.raises(ValueError):image_only(tmp_path/'bad.npy')

def test_labels_are_optional(tmp_path):
    data=image_only(SAMPLE)
    np.save(tmp_path/'a.npy',data)
    np.savez(tmp_path/'x.npz',image=data)
    np.savez(tmp_path/'y.npz',image=data,xy=np.array([[999.,-200.]]))
    for f in ('a.npy','x.npz','y.npz'):assert np.array_equal(data,image_only(tmp_path/f))
    orig=measure(data)
    assert orig[0]==measure(image_only(tmp_path/'y.npz'))[0]

def test_ten_label_free_fields_reproduce_archived_predictions(tmp_path):
    audit_source()
    cases=read(SAMPLE.parents[1]/'manifest.csv')
    raw=ROOT/'results/experimental'
    base=read(ROOT/'results/pairs/detections.csv')
    predictions={label:read(raw/(label+'.csv')) for label in ('confidence','patch','pixelflow')}
    assert len(cases)==10
    for r in cases:
        k=r['image_id']
        image=image_only(SAMPLE.parents[1]/r['file'])
        dest=tmp_path/k
        info=save(image,k,dest)
        assert info['default']=='starter'
        assert info['detections']==info['aligned']+info['raw_only']
        assert info['smoothed_detections']==info['aligned']+info['smoothed_only']
        align=read(dest/'changes.csv')
        assert len(align)==info['detections']+info['smoothed_only']
        raw_inds=[v['raw_id'] for v in align if v['raw_id']!='']
        sm_inds=[v['smoothed_id'] for v in align if v['smoothed_id']!='']
        assert len(set(raw_inds))==len(raw_inds)==info['detections']
        assert len(set(sm_inds))==len(sm_inds)==info['smoothed_detections']
        assert all(0<=float(v['displacement_px'])<=2. for v in align if v['status']=='aligned')
        for label in ('confidence','patch','pixelflow','gaussian'):
            expect=([v for v in base if v['image_id']==k and v['method']=='gaussian']
                    if label=='gaussian' else [v for v in predictions[label] if v['image_id']==k])
            got=read(dest/(('starter' if label=='confidence' else label)+'.csv'))
            assert len(got)==len(expect)
            for x,y in zip(got,expect):
                assert x['image_id']==y['image_id']==k
                for key in ('x','y','confidence','image_confidence'):
                    assert float(x[key])==pytest.approx(float(y[key]),abs=1e-10,rel=1e-10)
