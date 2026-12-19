"""Bundle aggregate results and one deterministic simulated example in a portable HTML page."""
import argparse, io, json,base64,hashlib
import numpy as np
from add_window import populate
from alerts import assemble
from pathlib import Path
from PIL import Image,ImageColor
from cascade_hunters import theory_index

HERE=Path(__file__).resolve().parent
SPECTRUM=['#0a1424','#202547','#38336b','#603e82','#984b80','#cd6372','#f78761','#ffbf6b','#ffea9b','#fff5d2']
C=np.array([ImageColor.getrgb(c) for c in SPECTRUM])
ramp=np.array([np.interp(np.linspace(0,1,256),np.linspace(0,1,len(C)),c) for c in C.T]).T.round().astype(np.uint8)

def picture(A,scale):
    # Display retains the sample locations, with a shared robust range within each renderer.
    z=np.clip((A.T[::-1]-scale[0])/(scale[1]-scale[0]),0.,1.)
    im=Image.fromarray(np.uint8(np.round(z*255.)))
    im.putpalette(ramp.flatten().tolist())
    f=io.BytesIO();im.save(f,format='PNG',optimize=True)
    return 'data:image/png;base64,'+base64.b64encode(f.getvalue()).decode()

def load(p):return json.loads(Path(p).read_text())

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--scores",type=Path,default=HERE.parent/"results/rescue")
    parser.add_argument('--root',type=Path,required=True,help='Survey-to-zoom working directory')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--display',type=Path,required=True,help='Output directory of study/window_data.py --display')
    a=parser.parse_args()
    idx=theory_index()
    fixed=[i for i,q in enumerate(idx) if q['theta']==1.06 and q['eps']==6 and q['w0w1']==.8]
    assert len(fixed)==1
    sample=fixed[0]
    group={}
    for arm in ['primary','common','continuous','curved','noise']:
        d={};path=a.root/'confirm'/arm
        grid=['zoom','bias33','gate33','both33']
        assays=load(a.root/'evidence'/('summary_'+arm+'.json'))
        d['n']=assays['fields']['zoom']['n']
        survey=np.load(path/'zoom'/'r000'/'survey.npy',mmap_mode='r')[sample]
        Z={};fields={}
        for field in grid:
            sub=path/field/'r000'
            rows=load(sub/'label.json')
            ix=[j for j,q in enumerate(rows) if q['source']==sample and q['drift']=='moderate']
            assert len(ix)==2 and [rows[k]['change'] for k in ix]==[0,1]
            assert np.array_equal(survey,np.load(sub/'survey.npy',mmap_mode='r')[sample])
            d['theta']=[idx[rows[k]['target']]['theta'] for k in ix]
            d['shift']=[rows[ix[0]]['dv'],rows[ix[0]]['dg']]
            Z[field]=np.load(sub/'target.npy',mmap_mode='r')[ix]
            result=load(a.root/'evidence'/(arm+'_'+field+'.json'))
            d['families']=result['families']
            values={}
            for method in ('shared','free','deleted_free','deleted_shared'):
                r=result['methods'][method]
                values[method]=dict(auc=r['macro_auc']['mean'],interval=r['macro_auc']['interval'],by=r['macro_auc']['values'],
                                   raw=[r['fpr_zero'],r['tpr_zero']],cut=[r['fpr'],r['tpr']])
            fields[field]=values
        scale=np.percentile(np.concatenate([survey.ravel(),*[q.ravel() for q in Z.values()]]),[1.,99.])
        d.update(survey=picture(survey,scale),scale=scale.tolist(),methods=fields,
                 target={f:[picture(z,scale) for z in v] for f,v in Z.items()})
        group[arm]=d
    data=json.dumps(group,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    doc=(HERE/'template.html').read_text()
    assert doc.count('%%DATA%%')==1
    doc=populate(doc,a.root,a.display,picture)
    doc=assemble(doc,a.scores)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(doc.replace('%%DATA%%',data))
    print('bytes',a.out.stat().st_size,'example theory index',sample, 'runs',sum(d['n']*4 for d in group.values()))
if __name__=='__main__':main()
