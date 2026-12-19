"""Build the standalone review page from the reproduced tables and image arrays.
Usage from the project root: python -m review.build --data data --results out --extra extra
"""
import bootstrap_paths
from pathlib import Path
import numpy as np
from PIL import Image
from atoms_challenge.data import read_manifest, read_sample
from scipy.ndimage import gaussian_filter
from study.model import ARMS
from tools.window import smaller_maxima
from supplement.diagnostics import scores,read
import json, csv, io, base64, argparse, math, hashlib

def png(arr):
    buffer=io.BytesIO()
    # No interpolation before display. The contrast transform is for viewing only.
    Image.fromarray(np.rint(255*np.clip(arr,0,1)**.78).astype('uint8')).save(buffer,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode('ascii')

def study(stage,source,results,extra):
    table=results/stage
    rows=scores(table)
    n=len(rows)
    look={v['image_id']:i for i,v in enumerate(rows)}
    all_metrics=json.loads((table/'analysis.json').read_text())
    curves=read(table/'selective.csv')
    records=[]
    ranks={}
    for arm in ARMS:
        rank=sorted(range(n),key=lambda i:(-rows[i]['s_'+arm],rows[i]['image_id']))
        ranks[arm]={i:j+1 for j,i in enumerate(rank)}
        fails=np.cumsum([rows[i]['f1']<.8 for i in rank])
        fields=['tp','fp','fn','matched_distance_sum_px']
        accum={key:np.cumsum([rows[i][key] for i in rank]).tolist() for key in fields}
        checks={round(float(v['requested_coverage'])*100):v for v in curves if v['method']==arm}
        stats=[]
        for pct in range(1,101):
            m=(pct*n+99)//100;j=m-1
            tp,fp,fn,dist=[accum[key][j] for key in fields]
            f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else 1.
            fail=int(fails[j])
            if pct in checks:
                v=checks[pct]
                assert int(v['accepted_images'])==m and int(v['tp'])==tp
                assert math.isclose(f1,float(v['f1'])) and math.isclose(fail/m,float(v['accepted_failure_rate']))
                if tp:assert math.isclose(dist/tp,float(v['mean_error_px']))
            stats.append([m,fail,round(f1,8),round(dist/tp,7) if tp else None])
        records.append(dict(arm=arm,curve=stats,alerts=all_metrics['methods'][arm]['points_90'],
                            time=all_metrics['methods'][arm]['timing_ms']['median']))
    cases=read(extra/stage/'review_cases.csv')
    if stage=='test':
        ids=['particlelocseg-ladder-00170-noise-%02d'%j for j in range(12)]
        ids+=['particlelocseg-ladder-00301-noise-00','particlelocseg-ladder-00474-noise-00']
        for field in ('matched_pf_only','unmatched_pf_only','unmatched_patch_only'):
            ids.append(max(cases,key=lambda r:int(r[field]))['image_id'])
    elif stage=='experimental':
        ids=list(look)
    elif stage=='wei':
        labels={r['image_id']:r['material_orientation'] for r in read(extra/stage/'calibration.csv')}
        # A fixed span of image keys. All 94 enter the tables, regardless of visibility here.
        ids=['wei-'+k for k in ('0000','0009','0023','0035','0123','0144','0254','0271','0289','0297')]
    ids=list(dict.fromkeys(ids))
    data=source/('ladder' if stage=='test' else stage)
    samples={r['image_id']:r for r in read_manifest(data) if r['image_id'] in ids}
    with np.load(table/'columns.npz',allow_pickle=False) as f:
        arrays={k:f[k] for k in f.files}
    ix=arrays['image_index'];number=arrays['column']
    markings=np.zeros(len(ix),np.uint8)
    for h,arm in enumerate(ARMS):
        idx=np.lexsort((number,ix,-arrays[arm]))
        marked=idx[len(ix)-len(ix)//10:]
        markings[marked]+=2**h
        assert int(arrays['matched'][marked].sum())==records[h]['alerts']['flagged_matched']
    pairrecords=read(results/'pairs'/'references.csv') if stage=='experimental' else []
    archive=extra/stage/'enhancement'
    report=json.loads((archive/'summary.json').read_text(encoding='utf-8'))
    assert report['parity'] and report['images']==n and report['raw']['f1']==all_metrics['all']['f1']
    pairrows={r['image_id']:r for r in read(archive/'by_image.csv')}
    assert sorted(pairrows)==list(look)
    # Choose examples by ID, never by the magnitude of the effect.
    for direction in ('down','up'):
        candidate=next((k for k,r in pairrows.items() if r['error_change']=='down' and r['detection_change']==direction),None)
        if candidate and candidate not in ids:
            ids.append(candidate)
            samples[candidate]=next(r for r in read_manifest(data) if r['image_id']==candidate)
    with np.load(archive/'columns.npz',allow_pickle=False) as nd:
        smooth={k:nd[k] for k in ['xy','image_index','ref_index','error_px']}
    items=[]
    for imid in ids:
        i=look[imid]
        raw,truth=read_sample(data,samples[imid])
        lo,hi=np.percentile(raw,[1,99])
        proc=(raw.astype(float)-lo)/max(1.e-12,hi-lo)
        which=np.flatnonzero(ix==i)
        pred=arrays['xy'][which]
        ref=arrays['ref_index'][which]
        assert len(truth)==rows[i]['fn']+rows[i]['tp']
        assert np.count_nonzero(ref<0)==rows[i]['fp']
        arr=[[round(float(x),3),round(float(y),3),int(q),int(mask)] for (x,y),q,mask in zip(pred,ref,markings[which])]
        caption=imid
        if stage=='test':
            caption='Scene '+str(int(imid.split('-')[2]))+'  /  view '+imid[-2:]
        elif stage=='experimental':
            caption='ParticleLocSeg  /  '+imid.split('-')[2]
        else:
            caption=imid+'  /  '+labels[imid]
        item=dict(id=imid,label=caption,w=raw.shape[1],h=raw.shape[0],ref=truth.round(3).tolist(),
                  small=np.flatnonzero(smaller_maxima(raw)).tolist(),
                  raw=png(proc),points=arr,ranks=[ranks[a][i] for a in ARMS],
                  scores=[round(rows[i]['s_'+a],8) for a in ARMS],pixel=rows[i]['pixel_size_nm'])
        # Display exactly the archived assignments, recomputing the image filter only.
        w=np.flatnonzero(smooth['image_index']==i)
        xy=smooth['xy'][w]
        ids_s=smooth['ref_index'][w]
        d1={int(t):(pred[k],arrays['error_px'][which[k]]) for k,t in enumerate(ref) if t>=0}
        d2={int(t):(xy[k],smooth['error_px'][w[k]]) for k,t in enumerate(ids_s) if t>=0}
        hist=[]
        rec=pairrows[imid]
        assert int(rec['gaussian_tp'])==len(d2) and len(d2)+int(rec['gaussian_fp'])==len(w)
        for j in range(len(truth)):
            a=d1.get(j)
            b=d2.get(j)
            state='both' if a and b else 'raw_only' if a else 'gaussian_only' if b else 'neither'
            for v in (a,b):
                if v:assert abs(np.linalg.norm(v[0]-truth[j])-v[1])<1.e-10
            shift=round(float(np.linalg.norm(a[0]-b[0])),6) if a and b else None
            hist.append([state,round(float(a[1]),6) if a else None,round(float(b[1]),6) if b else None,shift])
        assert all(sum(code==key for code, *_ in hist)==int(rec[key]) for key in ('both','raw_only','gaussian_only','neither'))
        if stage=='experimental':
            current=[r for r in pairrecords if r['image_id']==imid]
            assert [r['status'] for r in current]==[v[0] for v in hist]
        item['history']=hist
        item['smooth']=png(gaussian_filter(proc,1.))
        item['smoothPoints']=[[round(float(x),3),round(float(y),3),int(q),0] for (x,y),q in zip(xy,ids_s)]
        item['before']=float(rec['raw_f1'])
        item['after']=float(rec['gaussian_f1'])
        item['shared']=[float(rec[k+'_common_mean_px']) if rec[k+'_common_mean_px'] else None for k in ('raw','gaussian')]
        items.append(item)
    return dict(images=n,groups=all_metrics['scenes'],failed=all_metrics['failed_images'],
                metrics=records,items=items,paired={k:report[k] for k in ('both','raw_only','gaussian_only','neither',
                   'references','lower_common_error','lower_F1_among_lower_error','raw','gaussian','new_failures','recovered','image_counts')},
                headline=all_metrics['all'])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('data'))
    p.add_argument('--results',type=Path,default=Path('out'))
    p.add_argument('--extra',type=Path,default=Path('extra'))
    p.add_argument('--output',type=Path,default=Path('review.html'))
    p.add_argument('--without-wei',action='store_true')
    arg=p.parse_args()
    base=Path(__file__).parent
    stages=['test','experimental']+([] if arg.without_wei else ['wei'])
    data={s:study(s,arg.data,arg.results,arg.extra) for s in stages}
    template=(base/'template.html').read_text(encoding='utf-8')
    content=template.replace('/*STUDY_RECORDS*/',json.dumps(data,ensure_ascii=True,allow_nan=False,
             separators=(',',':')).replace('<','\\u003c').replace('>','\\u003e'))
    if arg.without_wei:content=content.replace('<option value="wei">Wei · 94 experimental</option>','')
    arg.output.write_text(content,encoding='utf-8')
    print(arg.output.name,arg.output.stat().st_size,{k:len(v['items']) for k,v in data.items()})
if __name__=='__main__':main()
