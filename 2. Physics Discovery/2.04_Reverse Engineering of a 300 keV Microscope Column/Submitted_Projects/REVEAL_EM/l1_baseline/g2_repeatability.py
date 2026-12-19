"""G2: predeclared 27-frame development experiment. Public API only."""
import json, hashlib, time
from pathlib import Path
from datetime import datetime
import numpy as np
from mlm3.column_oracle.client import ColumnClient
from g2_image_features import centroid, grating, self_test


def main():
    self_test()
    col = ColumnClient(host='127.0.0.1', port=8790)
    info = col.info()
    start = int(info['acquisitions'])
    assert info['level'] == 'L1' and info['seed']==int(__import__('os').environ['REVEAL_SEED']) and info['budget'] == 3000
    settings = [('baseline', None, 0., 0.)]
    for short in ['upper', 'lower']:
        for axis in ['x','y']:
            for sign in [-1, 1]:
                v = .5*sign
                settings.append((f'{short}_{axis}_{"p" if sign>0 else "m"}', 'image_deflector_'+short, v if axis=='x' else 0., v if axis=='y' else 0.))
    # Three blocks, independently shuffled non-baseline settings; deterministic design.
    rng = np.random.default_rng(20261216)
    plan = [(rep, *settings[i]) for rep in range(3) for i in [0, *rng.permutation(np.arange(1,9))]]
    assert start + len(plan) <= info['budget']
    out = Path.home()/'REVEAL-EM-results'/datetime.now().strftime('G2_repeat_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    (out/'plan.json').write_text(json.dumps({'info':info,'plan':plan},indent=2),encoding='utf-8')
    rows=[]
    print('SAVING:', out, flush=True)
    try:
        col.reset(); col.set_lens('c3_lens', .5)
        for i,(rep,name,element,x,y) in enumerate(plan,1):
            for d in ['image_deflector_upper','image_deflector_lower']:
                col.set_deflector(d, x if d==element else 0., y if d==element else 0.)
            t=time.perf_counter(); shot=col.acquire(exposure_s=.01,binning=2); dt=time.perf_counter()-t
            img=shot.pop('image'); state=col.state()
            path=out/f'{i:02d}_{name}.npz'
            np.savez_compressed(path,image=img)
            row={'index':i,'rep':rep,'setting':name,'element':element,'command':[x,y],'state':state,'metadata':shot,'seconds':dt,'shape':list(img.shape),'dtype':str(img.dtype),'image':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            with (out/'observations.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(row)+'\n')
            assert state['acquisitions']==start+i and img.shape==(2048,2048) and img.dtype==np.uint32
            px=float(shot['pixel_size_m']); assert np.isclose(px,28e-6,rtol=1e-6,atol=0)
            crop=img[896:1152,896:1152]
            row.update({'centroid_mm':(centroid(img,px)*1000).tolist(),'crop_fraction':float(crop.sum()/img.sum())})
            try: row.update(grating(crop,px))
            except ValueError as e: row['fft_error']=str(e)
            rows.append(row)
            with (out/'features.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(row)+'\n')
            print(f'{i:02d}/27 {name} centroid_mm={row["centroid_mm"]} acquisition_s={dt:.2f}',flush=True)
    finally:
        col.reset(); state=col.state()
        (out/'final_state.json').write_text(json.dumps(state,indent=2),encoding='utf-8')
    assert len(rows)==27 and state['acquisitions']==start+27
    stats={}
    for name,*_ in settings:
        rr=[r for r in rows if r['setting']==name]
        a=np.array([r['centroid_mm'] for r in rr]); valid=[r for r in rr if 'magnification' in r]
        stats[name]={'n':len(rr),'centroid_mean_mm':a.mean(0).tolist(),'centroid_sd_mm':a.std(0,ddof=1).tolist(),'min_crop_fraction':min(r['crop_fraction'] for r in rr),'fft_valid':len(valid)}
        if len(valid)>1:
            m=np.array([r['magnification'] for r in valid]); ang=np.array([r['rotation_mod90_deg'] for r in valid]); ang=ang[0]+(ang-ang[0]+45)%90-45
            stats[name].update(magnification_mean=float(m.mean()),magnification_sd=float(m.std(ddof=1)),rotation_mean_mod90_deg=float(ang.mean()%90),rotation_sd_deg=float(ang.std(ddof=1)))
    responses={}
    for short in ['upper','lower']:
        # Central differences, separation of +0.5 and -0.5 is 1 command unit.
        mat=np.column_stack([np.array(stats[f'{short}_{axis}_p']['centroid_mean_mm'])-stats[f'{short}_{axis}_m']['centroid_mean_mm'] for axis in ['x','y']])
        responses[short]=mat.tolist()
    result={'start_count':start,'end_count':state['acquisitions'],'new_acquisitions':27,'remaining':3000-state['acquisitions'],'statistics':stats,'centroid_response_mm_per_command':responses,'median_acquire_seconds':float(np.median([r['seconds'] for r in rows])),'limitations':'Three repeats per setting; centroid response is not physical coil gain or recovered geometry.'}
    (out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2)); print('SAVED:',out)

if __name__=='__main__': main()
