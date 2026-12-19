"""Independently verify sources, additive predictions, matching and input isolation."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

root=Path(__file__).resolve().parent
tree=json.loads((root/'wse2-tree.json').read_text(encoding='utf-8-sig'))
by_path={r['path']:r for r in tree}
hashes=[]
for image_id in range(1,36):
    for kind in ['image','label','bbox']:
        ext='txt' if kind=='bbox' else 'png'
        source=f'atomic_defects/WSe2/{kind}/{image_id}.{ext}'
        data=(root/'data'/source.replace('/','__')).read_bytes()
        item=by_path[source]
        if 'lfs' in item:
            assert hashlib.sha256(data).hexdigest()==item['lfs']['oid']
        else:
            assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==item['oid']
        if kind=='image': hashes.append(hashlib.sha256(data).hexdigest())
assert len(set(hashes))==35
calibration_bytes=(root/'recall_calibration.json').read_bytes()
calibration=json.loads(calibration_bytes)
digest=hashlib.sha256(calibration_bytes).hexdigest()
assert calibration['config_sha256']==hashlib.sha256((root/'recall_config.json').read_bytes()).hexdigest()
assert not calibration['diagnostic_labels_used']
indices=np.load(root/'masks/provisional_block8_seed125/k13.npz')['indices']
with (root/'results/recall_comparison/metrics.csv').open() as handle:
    rows=list(csv.DictReader(handle))
assert len(rows)==99
for row in rows:
    role,image_id,method=row['role'],row['image_id'],row['method']
    image=np.array(Image.open(root/'data'/f'atomic_defects__WSe2__image__{image_id}.png')).astype(float)/255
    values=image.ravel()[indices]
    observed=hashlib.sha256(indices.astype('<i8').tobytes()+values.astype('<f8').tobytes()).hexdigest()
    assert row['observation_sha256']==observed and row['calibration_sha256']==digest
    features=np.load(root/'results'/f'recall_{role}'/f'features_image{image_id}.npz')
    assert str(features['observation_sha256'])==observed
    if role!='development':
        run=json.loads((root/'results'/f'recall_{role}'/'run.json').read_text())
        assert run['recall_calibration_sha256']==digest and not run['labels_used']
    saved=np.load(root/'results/recall_comparison'/f'predictions_{role}_image{image_id}_{method}.npz')
    points=saved['coordinates_yx']
    boxes=np.loadtxt(root/'data'/f'atomic_defects__WSe2__bbox__{image_id}.txt',ndmin=2)
    assert boxes.shape[1]==5 and np.all(boxes[:,0]==0)
    truth=boxes[:,[2,1]]*1024-.5
    distances=np.linalg.norm(points[:,None]-truth[None,:],axis=2)
    match=maximum_bipartite_matching(csr_matrix(distances<=5),perm_type='column')
    tp=int(np.sum(match>=0))
    assert tp==int(row['tp']) and len(points)-tp==int(row['fp']) and len(truth)-tp==int(row['fn'])
    pi,ti=saved['matched_prediction_indices'],saved['matched_truth_indices']
    assert len(set(pi))==len(set(ti))==tp
    assert np.allclose(distances[pi,ti],saved['errors_px'])
    if len(points)>1: assert cKDTree(points).query(points,k=2)[0][:,1].min()>8
    if method=='sparse_consensus_rescue':
        core=np.load(root/'results/recall_comparison'/f'predictions_{role}_image{image_id}_current_direct.npz')['coordinates_yx']
        assert np.array_equal(points[:len(core)],core)
for name in ['features_image1.npz','candidates_image1_lattice_site_direct_k13.npz','candidates_image1_harmonic_lattice_sites_k13.npz']:
    original=np.load(root/'results/recall_smoke'/name)
    control=np.load(root/'results/recall_smoke_input_control'/name)
    for key in original.files: assert np.array_equal(original[key],control[key]), (name,key)
report=dict(status='PASS',source_files_verified=105,unique_source_images=35,scored_rows=99,
    independent_maximum_matching=True,all_current_predictions_retained=True,
    measured_coordinates_and_values_identical=True,unobserved_pixel_control='bitwise identical features and both baselines',
    calibration_sha256=digest,official_split=None,acquisition_ids_invented=False)
(root/'results/recall_comparison/verification.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
