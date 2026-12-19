"""Build the standalone viewer from the two recorded model histories, no new experiment."""
import json,base64,csv
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;root=D.parent;tbl=root/'cycles'
def arr(x):
    return base64.b64encode(np.ascontiguousarray(x,dtype='<f8').tobytes()).decode('ascii')
def main():
    surf=np.load(root/'background/twin/replay/software/inputs/standard/surface.npy',allow_pickle=False)
    assert surf.shape==(288,288)
    d={'surface':arr(surf),'model':{}}
    for prog in 'AB':
        folder=tbl/'repeat'/prog
        data=np.load(folder/'selected.npz',allow_pickle=False)
        terms=list(csv.DictReader((folder/'modes.csv').open()))
        names=['rate_per_s','x_at_256_nm','y_at_256_nm','z_at_256_nm']
        coeff=[[float(x[k])for k in names]for x in terms]
        assert len(coeff)==40
        curve=[[float(x[k])for k in ['peak_xyz_nm','rms_height_nm','ne_mK','ne_bound_nm','repeated_peak_bound_nm','uniform_nm','simple_clock_nm']]for x in csv.DictReader((tbl/'timeline.csv').open())if x['programme']==prog and int(x['wait_s'])<=720]
        assert len(curve)==721
        d['model'][prog]=dict(modes=coeff,xy=arr(data['cold_motion_nm']),z=arr(data['cold_image_nm']),curve=curve,waits=data['waits_s'].tolist())
    template=(D/'view.template.txt').read_text()
    (root/'index.html').write_text(template.replace('%%ARCHIVE%%',json.dumps(d,separators=(',',':'))))
if __name__=='__main__':main()
