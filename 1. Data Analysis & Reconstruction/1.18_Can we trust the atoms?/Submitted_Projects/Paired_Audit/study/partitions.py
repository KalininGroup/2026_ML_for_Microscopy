"""Study partition and data-integrity checks. Francisco Angulo de Lafuente, MIT."""
import collections
import hashlib
import json
from pathlib import Path
import numpy as np
from atoms_challenge.data import read_manifest, read_sample, split_for_group

def split_ids():
    ids=[f'particlelocseg-ladder-{i:05d}' for i in range(30,500)]
    dev=sorted([g for g in ids if split_for_group(g)=='validation'],
               key=lambda g:hashlib.sha256(('118/fit/v1/'+g).encode()).hexdigest())
    test=sorted(set(ids)-set(dev))
    assert (len(dev),len(test))==(87,383)
    return dict(fit=dev[:45],pilot=dev[45:],test=test)

def check_data(path):
    split=split_ids()
    owners={g:s for s,groups in split.items() for g in groups}
    views=collections.defaultdict(set)
    coords={}
    fingerprints={}
    pixels={}
    sha=hashlib.sha256()
    rows=read_manifest(path)
    for r in rows:
        group=r['group_id']
        assert r['split']==split_for_group(group) and group in owners
        assert r['image_id']==group+'-'+r['noise_level']
        views[group].add(r['noise_level'])
        img,xy=read_sample(path,r)
        assert np.isfinite(img).all() and np.isfinite(xy).all()
        canonical=xy[np.lexsort((xy[:,1],xy[:,0]))].astype('<f8')
        c=hashlib.sha256(canonical.tobytes()).hexdigest()
        p=hashlib.sha256(img.astype('<f4').tobytes()).hexdigest()
        if coords.setdefault(group,c)!=c:
            raise ValueError('Coordinates differ within scene '+group)
        if fingerprints.setdefault(c,owners[group])!=owners[group] or pixels.setdefault(p,owners[group])!=owners[group]:
            raise ValueError('Content crossing partitions: '+group)
        sha.update((r['image_id']+' '+p+' '+c+'\n').encode())
    assert len(rows)==len(owners)*12 and set(views)==set(owners)
    assert all(v=={f'noise-{i:02d}' for i in range(12)} for v in views.values())
    return dict(n_images=len(rows),n_groups=len(views),unique_coordinate_sets=len(fingerprints),
                unique_image_arrays=len(pixels),cross_split_collisions=0,content_sha256=sha.hexdigest(),
                sizes={s:len(g) for s,g in split.items()})

def partition_rows(path,stage):
    groups=set(split_ids()[stage])
    return [r for r in read_manifest(path) if r['group_id'] in groups]

