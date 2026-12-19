from pathlib import Path
import json,zipfile,sys
import cv2,numpy as np,pandas as pd
from .morphology import extract_features
from PIL import Image
BASE=Path(__file__).resolve().parent
from .report import save,process,finish
def run(tem,sem,out):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(3)
    rows=[];links=[];pairs=[]
    def load(z,end):
        names=[n for n in z.namelist() if n.endswith('/'+end) and (z is not t or n.startswith('TEM_E1/'))]
        if len(names)!=1:raise ValueError((end,names))
        return cv2.imdecode(np.frombuffer(z.read(names[0]),np.uint8),-1)
    with zipfile.ZipFile(tem) as t:
        for case,s in json.loads((BASE/'calibration.json').read_text()).items():
            img=load(t,'imagesTr/'+case+'_0000.png')
            save(out,case,img)
            a=load(t,'labelsTr/'+case+'.png');b=load(t,'validation/'+case+'.png')
            process(out,rows,links,case,'Manual',s,img,a,'Reference')
            process(out,rows,links,case,'E1',s,img,b,'Out of fold')
            ref,pred=rows[-2:]
            pairs.append(dict(case=case,dice=2*((a>0)&(b>0)).sum()/((a>0).sum()+(b>0).sum()),
              manual_nm=ref['edt_median_nm'],predicted_nm=pred['edt_median_nm'],
              delta_nm=pred['edt_median_nm']-ref['edt_median_nm'],
              length_change_pct=100*(pred['skeleton_um']/ref['skeleton_um']-1),
              area_change_pct=100*(pred['area_um2']/ref['area_um2']-1)))
    with zipfile.ZipFile(sem) as z:
        s=json.loads(z.read('SEM_pipeline/metadata.json'))['xy_nm']
        for i in range(25,32):
            case=f'SEM_{i:04}';img=load(z,'images/'+case+'.png');save(out,case,img)
            for k in (['manual','S1','S3'] if i==31 else ['S0','S1','S3']):
                a=load(z,'masks/'+k+'/'+case+'.png')
                v=load(z,'valid/S0/'+case+'.png') if k=='S0' else None
                status={'manual':'Reference','S0':'Unverified propagation'}.get(k,'Adaptation image' if i==31 else 'QC failed')
                process(out,rows,links,case,k,s,img,a,status,v)
    finish(out,rows,links,pairs)
if __name__=="__main__":run(*sys.argv[1:])
