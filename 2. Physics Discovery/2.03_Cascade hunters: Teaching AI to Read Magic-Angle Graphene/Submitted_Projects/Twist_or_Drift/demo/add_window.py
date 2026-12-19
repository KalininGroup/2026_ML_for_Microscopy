"""Generate a small normalized graphic and supply fitted parameters for every crop."""
from pathlib import Path
import numpy as np
import json


def populate(doc,root,directory,picture):
    d=json.loads((root/'transfer/matched_windows.json').read_text())
    assert d['method']=='nearest_to_nearest_profiled'
    obj={}
    for name,v in d['samples'].items():
        with np.load(directory/('nearest_'+name+'.npz'),allow_pickle=False) as data:
            np.testing.assert_array_equal(data['bias'],np.linspace(-40,40,161))
            np.testing.assert_array_equal(data['gate'],np.arange(-32,33))
            z=data['normalised']
        if not (z.shape==(161,65) and np.isfinite(z).all()):raise ValueError(name)
        # 8-bit clipped display only. Do not distribute any solver arrays.
        block={'image':picture(z,(0.,4.5))}
        table={(a['bias_limit_mV'],a['left_V']):a for a in v if a['left_V'] is not None}
        assert len(table)==196
        for arm in ('fixed','profiled'):
            full=v[0][arm]['survey']
            assert all(a[arm]['survey']==full for a in v)
            preds=[table[(w,g)][arm]['target'] for w in [40,30,20,10] for g in range(-32,17)]
            changed=sum(q[0]!=full[0] for q in preds)
            block[arm]=dict(full=full,values=preds,changed=changed)
        obj[name]=block
    assert len(obj)==8 and obj['native_qmc']['profiled']['changed']==177
    text=json.dumps(obj,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    here=Path(__file__).parent
    for kind in ('css','html','js'):
        marker='%%CROP'+kind.upper()+'%%'
        assert doc.count(marker)==1
        doc=doc.replace(marker,(here/('window.'+kind)).read_text())
    assert doc.count('%%WINDOWS%%')==1
    return doc.replace('%%WINDOWS%%',text)
