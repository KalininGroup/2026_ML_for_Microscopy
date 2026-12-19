"""Optional, audit the numeric THF constants against the arXiv supplement.

Requires poppler's pdftotext and a user-supplied copy of arXiv:2303.03429. The
PDF is not redistributed. Table coordinates are explicit, no OCR is used.
"""
from pathlib import Path
import subprocess,sys,re,hashlib
import numpy as np
from cascade_hunters.params import thf_params
from extended_parameters import parameters

def parse(pdf):
    txt=subprocess.check_output(['pdftotext','-layout','-f','97','-l','116',str(pdf),'-']).decode()
    for t in range(96,115,2):
        page=txt.split('\f')[t-96]
        assert ('θ = %.2f°'%(t/100)) in page
        t1=page.index('TABLE S%d.'%(t-66))
        hp=[line.strip().split() for line in page[:t1].splitlines() if re.match(r'^\s+0\.(90|80|70) ',line)]
        assert len(hp)==3
        interact=page[t1:]
        tab=[x.strip().split() for x in interact.splitlines() if x.strip() and x.split()[0] in ('U1','U2','W1,2','W3,4','J','K') and len(x.split())>23]
        start=next(i for i,row in enumerate(tab) if row[0]=='U1')
        for h in hp:
            a=int(round(float(h[0])*10))
            rows=tab[start+6*(10-a):start+6*(11-a)]
            assert [x[0] for x in rows]==['U1','U2','W1,2','W3,4','J','K'],(t,a)
            vals=list(map(float,h[8:13]+[h[5]]+[x[5] for x in rows]))
            yield t,a,vals

if __name__=='__main__':
    pdf=Path(sys.argv[1])
    print('PDF SHA256',hashlib.sha256(pdf.read_bytes()).hexdigest())
    for t,a,vals in parse(pdf):
        if t==110 and a==7:continue
        obs=parameters(t/100,6,a/10,control=vals if 100<=t<=110 else None)['thf']
        if 100<=t<=110:
            ref=thf_params(t/100,6,a/10)['thf']
            for key in ref:
                if not np.isclose(obs[key],ref[key],atol=1.e-9,rtol=0.):
                    raise ValueError((t,a,key,obs[key],ref[key]))
            print(t,a,'all %d parameters agree with kit'%len(ref))
        else:
            assert obs==parameters(t/100,6,a/10,control=vals)['thf']
            print(t,a,'all entries agree with published tables')
