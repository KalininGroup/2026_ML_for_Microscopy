"""Checks on isolated fixtures. None is used as evidence in the study."""
from pathlib import Path
import csv, json
import bootstrap_paths
import numpy as np
import pytest
from atoms_challenge.data import save_dataset, read_manifest
from atoms_challenge.metrics import localization_metrics, pooled, selective_curve
from study.model import ARMS, WIDTH, design, detector, inference, fit, target, make_patches, pixel_x, patch_x
from study.analysis import analyze, decision, scene_boot
from study.pipeline import audit_source, arrays, parity, export_csv, manifest_subset
from study.partitions import split_ids

def fake_models():
    return {name:dict(mean=np.zeros(d),scale=np.ones(d),coefficients=np.full(d,.02),intercept=-.5)
            for name,d in WIDTH.items()}

def test_code_and_partition():
    assert audit_source()['verified_files']==29
    d=split_ids()
    assert [len(d[i]) for i in ('fit','pilot','test')]==[45,42,383]
    assert len(set.union(*(set(v) for v in d.values())))==470
    with pytest.raises(ValueError):
        fit(None,[dict(split='test')],None)
    with pytest.raises(ValueError):
        fit(None,[dict(split='validation',group_id=d['pilot'][0])],None)

def test_patch_xy_at_edges():
    y,x=np.mgrid[0:17,0:15]
    src=(x+15*y)/300
    xy=np.array([[10,7],[0,0],[14,16]],dtype=float)
    a=make_patches(dict(xy=xy,processed=src)).reshape(-1,9,9)
    assert np.allclose(a[:,4,4],[src[7,10],src[0,0],src[16,14]])
    assert np.isclose(a[1,3,2],src[1,2])
    assert np.isclose(a[2,5,6],src[15,12])

def test_frozen_features_invariant_to_batch():
    p=np.random.default_rng(16).uniform(size=(17,81)).astype('float32')
    perm=np.random.default_rng(99).permutation(len(p))
    for f,d in [(pixel_x,12),(patch_x,25)]:
        a=f(p)
        assert a.shape==(17,d) and np.ptp(a)>0
        assert np.array_equal(a[perm],f(p[perm]))
        assert np.array_equal(a,np.vstack([f(b[None,:]) for b in p]))
        assert np.array_equal(a,np.vstack([f(p[:5]),f(p[5:])]))

def test_blank_and_reproducibility():
    models=fake_models()
    img=np.ones((24,24))
    xy,points,scores,_=inference(img,'flat',models)
    assert not len(xy) and all(s==0 for s in scores.values())
    assert all(len(v)==0 for v in points.values())
    img[3,6]=5.
    img[20,21]=2.
    a=inference(img,'same',models)
    inference(img.T,'other',models)
    b=inference(img,'same',models)
    assert a[2]==b[2]
    assert np.array_equal(a[0],detector(img)['xy'])
    for k in ARMS:
        assert np.array_equal(a[1][k],b[1][k])
    assert design(detector(img)).shape==(2,39)

def test_scene_boot_matches_explicit_resampling_and_ties():
    rows=[]
    for i,group in enumerate(['a','a','a','b','b','c','c','c','c']):
        met=localization_metrics([[2,2]]*max(0,i%3),[[2,2]])
        rows.append(dict(image_id=f'im{i}',group_id=group,
                         **{'s_'+a:float((i+j)%3) for j,a in enumerate(ARMS)},**met))
    rng=np.random.Generator(np.random.PCG64(1182026))
    counts=rng.multinomial(3,np.full(3,1/3),size=64)
    _,full=scene_boot(rows,ARMS,draws=64)
    for name in ARMS:
        values=[]
        for c in counts:
            sample=[dict(r,image_confidence=r['s_'+name]) for j,g in enumerate('abc')
                    for _ in range(c[j]) for r in rows if r['group_id']==g]
            info=selective_curve(sample)[1]
            v=info['accepted_failure_rate']
            values.append([v*info['accepted_images'],v,info['f1']])
        assert np.allclose(full[name],values,atol=1.e-14)

def test_end_to_end_and_official_roundtrip(tmp_path):
    base=tmp_path/'data'
    out=tmp_path/'study'
    out.mkdir()
    def inputs():
        for i in range(12):
            img=np.zeros((32,32))
            if i%4:
                img[15,5]=3.
            if i%3==0:
                img[7,22]=2.
            yield dict(image=img,xy=[[5.,15.]],image_id=f'im{i:03}',group_id=f'g{i//3}',split='validation',
                       domain='fixture',noise_level=f'n{i%3}',pixel_size_nm='',source='test')
    save_dataset(inputs(),base,{'dataset':'fixture'})
    items=read_manifest(base)
    subset=tmp_path/'mini'
    manifest_subset(base,subset,items)
    rows,cols=arrays(items,fake_models(),base,lambda:0)
    assert parity(rows,cols,subset,'validation',out,lambda:0)
    data=analyze(rows,cols,out,draws=128)
    assert data['images']==12 and data['scenes']==4
    assert data['all']['tp']==9 and data['all']['fp']==4
    for arm in ARMS:
        assert data['methods'][arm]['at_50']['accepted_images']==6
        with (out/(arm+'.csv')).open(newline='') as f:
            rec=list(csv.DictReader(f))
        assert set(r['image_id'] for r in rec)=={r['image_id'] for r in rows}
        assert sum(r['x']=='' and r['y']=='' for r in rec)==2
    data['csv_parity']=True
    assert decision(data,data)['default']=='confidence'

def test_no_accidental_promotion():
    import copy
    methods={a:dict(at_50=dict(failures=11 if a!='pixelflow' else 10),
                    timing_ms=dict(median_added=8.)) for a in ARMS}
    ok={'methods':methods,'csv_parity':True,'paired_scene_bootstrap':
        {'pixelflow_minus_'+a:{'failures':[-3,-1],'f1':[-.005,.1]} for a in ('confidence','patch')}}
    assert decision(ok,ok)['promote']
    for key in ('confidence','patch'):
        m=copy.deepcopy(ok)
        m['paired_scene_bootstrap']['pixelflow_minus_'+key]['failures'][1]=0
        assert not decision(ok,m)['promote']
        m=copy.deepcopy(ok)
        m['methods'][key]['at_50']['failures']=10
        assert not decision(m,ok)['promote']
    m=copy.deepcopy(ok)
    m['paired_scene_bootstrap']['pixelflow_minus_confidence']['f1'][0]=-.00501
    assert not decision(ok,m)['promote']

def test_exact_life_rule_and_no_periodic_leakage():
    from scipy.ndimage import convolve
    from study.model import RINGS, T
    p=np.random.default_rng(1168).choice([.1,.25,.5,.75,.9],size=(31,81)).astype('float32')
    expected=[]
    kernel=np.ones((1,3,3),dtype=np.int16)
    kernel[0,1,1]=0
    for t in T:
        live=(p.reshape(-1,9,9)>=t).astype(np.int16)
        n=convolve(live,kernel,mode='constant',cval=0)
        evolved=((n==3)|((live==1)&(n==2))).reshape(-1,81)
        expected.extend(evolved[:,r].mean(1) for r in RINGS[:4])
    assert np.allclose(pixel_x(p),np.column_stack(expected),rtol=0,atol=5.e-8)

def test_verified_buffer_and_checked_local_source(tmp_path,monkeypatch):
    from tools import prepare_data as tool
    from atoms_challenge.data import read_sample
    import pickle,hashlib
    source=tmp_path/'source.pkl'
    b=pickle.dumps(dict(images=[np.arange(12.).reshape(3,4)]*10,points=[np.array([[2,1]])]*10))
    source.write_bytes(b)
    expected=hashlib.sha256(b).hexdigest()
    spec=dict(file='fixture.pkl',bytes=len(b),md5=hashlib.md5(b).hexdigest())
    monkeypatch.setitem(tool.SOURCES,'experimental',spec)
    monkeypatch.setattr(tool,'EXPERIMENTAL_SHA',expected)
    tool.prepare('experimental',tmp_path,source)
    ds=tmp_path/'experimental'
    r=read_manifest(ds)[0]
    assert np.array_equal(read_sample(ds,r)[1],[[1.,2.]])
    assert source.read_bytes()==b
    source.write_bytes(b[:-1]+bytes([b[-1]^1]))
    with pytest.raises(ValueError):
        tool.fetch_verified('experimental',source)

