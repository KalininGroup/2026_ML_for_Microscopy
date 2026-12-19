"""Run in the colleague's existing Colab notebook namespace, AFTER detector
definition/configuration cells (through configuration cell), NOT full mapping.
Upload round2_shared_test_pixels.csv to /content. Then:
    %run -i /content/peer_round2_export.py
No retraining, changes to existing map results, or expert labels are used.
Returns native ordered approach arrays as well as frozen detector predictions.
"""
from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd

def export_peer_round2():
    required = ['INPUT_DIR','MODEL_PATH','TRAINING_NAMES','open_nhf',
                'prepare_sample','hybrid_contact_detection_final','load_or_train_model']
    absent = [k for k in required if k not in globals()]
    if absent:
        raise RuntimeError('Run detector definitions and configuration first: ' + ', '.join(absent))
    candidates = [Path('/content/round2_shared_test_pixels.csv'),Path('round2_shared_test_pixels.csv')]
    file = next((p for p in candidates if p.is_file()),None)
    if file is None:
        raise FileNotFoundError('Upload round2_shared_test_pixels.csv to Colab.')
    table = pd.read_csv(file)
    assert len(table)==40 and table['Curve ID'].is_unique
    assert table['Curve ID'].str.fullmatch(r'R2-\d{3}').all()
    assert table[['NHF filename','row','col']].duplicated().sum()==0
    for col in ('row','col'):
        assert table[col].notna().all() and (table[col]==table[col].astype(int)).all()
    # Use her existing trusted trained model. Do not fit on the comparison curves.
    model, model_sha = load_or_train_model(
        Path(MODEL_PATH),[Path(INPUT_DIR)/n for n in TRAINING_NAMES],
        globals().get('PREVIOUS_RESULTS_DIR'),train_if_missing=False)
    arrays={}; records=[]
    folder=Path('/content/peer_round2_results') if Path('/content').is_dir() else Path('peer_round2_results')
    folder.mkdir(exist_ok=True)
    for filename, group in table.groupby('NHF filename',sort=False):
        path=Path(INPUT_DIR)/filename
        print(filename)
        reader=None; topo=None; error=None
        if not path.is_file():
            error='File unavailable'
        else:
            try:
                reader,topo=open_nhf(path)
            except Exception as exc:
                error=f'{type(exc).__name__}: {exc}'
        for rec in group.to_dict('records'):
            rid=rec['Curve ID']; row=int(rec['row']); col=int(rec['col'])
            result=dict(rec)
            result.update(source_state='unavailable' if reader is None else 'evaluated',
                          source_error=error, native_points=0, native_topography_nm=np.nan,
                          native_start_z_nm=np.nan,native_end_z_nm=np.nan,
                          contact_final_nm=np.nan, contact_conv_nm=np.nan,
                          contact_ml_nm=np.nan, method='',status='')
            if reader is not None:
                try:
                    if not (0<=row<topo.shape[0] and 0<=col<topo.shape[1]):
                        raise ValueError('Pixel outside scan.')
                    result['native_topography_nm']=float(topo[row,col])
                    sample=prepare_sample(reader,row,col)
                    z,F=sample['z'],sample['F']
                    if z is not None and F is not None:
                        z=np.asarray(z,float);F=np.asarray(F,float)
                        assert z.ndim==F.ndim==1 and z.shape==F.shape
                        arrays[rid+'_native_z_nm']=z
                        arrays[rid+'_native_F_nN']=F
                        result['native_points']=len(z)
                        if len(z):
                            result['native_start_z_nm']=float(z[0])
                            result['native_end_z_nm']=float(z[-1])
                    # This is exactly her notebook's three-stage detector.
                    # No conversion of contact_final_nm to Peng's indices is assumed.
                    out=hybrid_contact_detection_final(sample,model)
                    for k in ('contact_final_nm','contact_conv_nm','contact_ml_nm',
                              'method','status','error','ambiguous','std_nm','spread_nm',
                              'ml_probability','fallback_contact_nm'):
                        result[k]=out.get(k,np.nan)
                except Exception as exc:
                    result['source_state']='error'
                    result['source_error']=f'{type(exc).__name__}: {exc}'
            records.append(result)
        del reader,topo
    results=pd.DataFrame(records).set_index('Curve ID').reindex(table['Curve ID']).reset_index()
    results.to_csv(folder/'peer_round2_predictions.csv',index=False)
    np.savez_compressed(folder/'peer_round2_native_approach.npz',**arrays)
    (folder/'model_provenance.json').write_text(json.dumps({
        'model_sha256':model_sha,'training_filenames':list(TRAINING_NAMES),
        'note':'Original frozen three-stage pipeline. No expert annotations loaded.',
        'pipeline_settings':globals()['pipeline_settings']() if 'pipeline_settings' in globals() else {}
    },indent=2))
    archive=shutil.make_archive(str(folder),'zip',root_dir=folder)
    print('Source states:',results.source_state.value_counts().to_dict())
    print('Detector statuses:',results.status.value_counts().to_dict())
    print('Saved',archive)
    try:
        from google.colab import files
    except ImportError:
        pass
    else:
        files.download(archive)
    return results

peer_round2_results=export_peer_round2()
