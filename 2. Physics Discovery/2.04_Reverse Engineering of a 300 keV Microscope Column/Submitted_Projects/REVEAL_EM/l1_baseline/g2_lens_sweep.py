"""17-frame fixed design: baseline and four projection lenses at +/-3%, +/-10%."""
import json, hashlib, time
from pathlib import Path
from datetime import datetime
import numpy as np
from mlm3.column_oracle.client import ColumnClient
from g2_image_features import centroid, grating, self_test


def main():
    self_test(); col=ColumnClient(host='127.0.0.1',port=8790)
    info=col.info(); start=int(info['acquisitions'])
    assert info['level']=='L1' and info['seed']==int(__import__('os').environ['REVEAL_SEED']) and info['budget']==3000
    lenses=['diffraction_lens','intermediate_lens','projector_lens_1','projector_lens_2']
    plan=[(None,1.)]+[(name,v) for name in lenses for v in [.90,.97,1.03,1.10]]
    assert start+len(plan)<=info['budget']
    out=Path.home()/'REVEAL-EM-results'/datetime.now().strftime('G2_lens_%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True,exist_ok=False)
    (out/'plan.json').write_text(json.dumps({'info':info,'plan':plan},indent=2),encoding='utf-8')
    # Allowed public metadata; never query hidden values.
    (out/'public_nominal.json').write_text(json.dumps(col.nominal(),indent=2),encoding='utf-8')
    print('PUBLIC NOMINAL:',json.dumps(col.nominal()),flush=True)
    rows=[]
    try:
        for i,(lens,v) in enumerate(plan,1):
            col.reset(); col.set_lens('c3_lens',.5)
            if lens: col.set_lens(lens,v)
            t=time.perf_counter(); shot=col.acquire(exposure_s=.01,binning=2); dt=time.perf_counter()-t
            img=shot.pop('image'); state=col.state(); path=out/f'{i:02d}.npz'; np.savez_compressed(path,image=img)
            row={'index':i,'lens':lens,'excitation':v,'state':state,'metadata':shot,'seconds':dt,'image':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'shape':list(img.shape),'dtype':str(img.dtype)}
            with (out/'observations.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
            assert state['acquisitions']==start+i and img.shape==(2048,2048) and img.dtype==np.uint32
            px=float(shot['pixel_size_m']); assert np.isclose(px,28e-6,rtol=1e-6,atol=0)
            crop=img[896:1152,896:1152]; total=int(img.sum()); row['sum_counts']=total
            if total>0:
                row.update(centroid_mm=(centroid(img,px)*1e3).tolist(),crop_fraction=float(crop.sum()/total))
                try: row.update(grating(crop,px))
                except ValueError as e: row['fft_error']=str(e)
            else: row['fft_error']='empty image'
            rows.append(row)
            with (out/'features.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps({k:v for k,v in row.items() if k not in ('state','metadata','sha256')},allow_nan=False),flush=True)
    finally:
        col.reset(); final=col.state(); (out/'final_state.json').write_text(json.dumps(final,indent=2),encoding='utf-8')
    assert len(rows)==17 and final['acquisitions']==start+17
    print('ACQUISITIONS:',start,'->',final['acquisitions']); print('SAVED:',out)
if __name__=='__main__':main()
