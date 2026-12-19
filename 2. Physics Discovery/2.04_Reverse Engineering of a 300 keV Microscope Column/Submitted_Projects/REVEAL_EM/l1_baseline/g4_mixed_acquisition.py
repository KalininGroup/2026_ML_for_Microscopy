"""G4: 48 mixed lens/deflector images; public commands only."""
import hashlib, json, time
from datetime import datetime
from pathlib import Path
import numpy as np
from mlm3.column_oracle.client import ColumnClient
from g2_image_features import centroid

LENSES=['diffraction_lens','intermediate_lens','projector_lens_1','projector_lens_2']

def main():
    col=ColumnClient(host='127.0.0.1',port=8790)
    info=col.info(); start=int(info['acquisitions'])
    assert info['level']=='L1' and info['seed']==int(__import__('os').environ['REVEAL_SEED']) and info['budget']==3000
    contexts=[('train',lens,v) for lens in LENSES for v in [.94,1.06]]
    contexts += [('holdout',lens,v) for lens,v in zip(LENSES,[.95,1.05,.95,1.05])]
    plan=[(split,lens,v,short,x) for split,lens,v in contexts
          for short in ['upper','lower'] for x in [-.5,.5]]
    assert len(plan)==48 and start+len(plan)<=info['budget']
    out=Path.home()/'REVEAL-EM-results'/datetime.now().strftime('G4_mixed_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    (out/'plan.json').write_text(json.dumps(dict(info=info,plan=plan),indent=2),encoding='utf-8')
    print('SAVING:',out,flush=True)
    rows=[]
    try:
        for i,(split,lens,v,short,x) in enumerate(plan,1):
            col.reset(); col.set_lens('c3_lens',.5); col.set_lens(lens,v)
            col.set_deflector('image_deflector_'+short,x,0.)
            t=time.perf_counter(); shot=col.acquire(exposure_s=.01,binning=2); dt=time.perf_counter()-t
            img=shot.pop('image'); state=col.state(); path=out/f'{i:02d}.npz'
            np.savez_compressed(path,image=img)
            row=dict(index=i,split=split,lens=lens,excitation=v,deflector=short,command_x=x,
                     state=state,metadata=shot,seconds=dt,image=path.name,
                     sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     shape=list(img.shape),dtype=str(img.dtype),sum_counts=int(img.sum()))
            with (out/'observations.jsonl').open('a',encoding='utf-8') as log:
                log.write(json.dumps(row)+'\n')
            assert state['acquisitions']==start+i and img.shape==(2048,2048) and img.dtype==np.uint32
            px=float(shot['pixel_size_m']); assert np.isclose(px,28e-6,rtol=1e-6,atol=0)
            if img.sum()>0:
                row['centroid_mm']=(centroid(img,px)*1000).tolist()
                row['crop_fraction']=float(img[896:1152,896:1152].sum()/img.sum())
                # Warn if any counts lie in the outer 8 camera pixels.
                edge=img[:8,:].sum()+img[-8:,:].sum()+img[8:-8,:8].sum()+img[8:-8,-8:].sum()
                row['edge_fraction']=float(edge/img.sum())
            else: row['quality_error']='empty image'
            rows.append(row)
            with (out/'features.jsonl').open('a',encoding='utf-8') as log:
                log.write(json.dumps(row)+'\n')
            print(f'{i:02d}/48 {split} {lens}={v:.2f} {short} x={x:+.1f} centroid={row.get("centroid_mm")} dt={dt:.2f}s',flush=True)
    finally:
        col.reset(); final=col.state()
        (out/'final_state.json').write_text(json.dumps(final,indent=2),encoding='utf-8')
    assert len(rows)==48 and final['acquisitions']==start+48
    response=[]
    for split,lens,v in contexts:
        for short in ['upper','lower']:
            pair=sorted([r for r in rows if r['split']==split and r['lens']==lens and r['excitation']==v and r['deflector']==short],key=lambda r:r['command_x'])
            valid=all('centroid_mm' in r and r['edge_fraction']<.001 for r in pair)
            item=dict(split=split,lens=lens,excitation=v,deflector=short,valid=valid)
            if valid:
                item['response_mm_per_command']=(np.array(pair[1]['centroid_mm'])-pair[0]['centroid_mm']).tolist()
            response.append(item)
    summary=dict(start_count=start,end_count=final['acquisitions'],remaining=3000-final['acquisitions'],
                 response=response,valid_pairs=sum(r['valid'] for r in response))
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2)); print('SAVED:',out)

if __name__=='__main__':main()
