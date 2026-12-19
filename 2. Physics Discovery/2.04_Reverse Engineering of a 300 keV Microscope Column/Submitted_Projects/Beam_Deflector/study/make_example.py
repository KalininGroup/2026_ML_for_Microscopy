"""Generate one new algebraic input, independently of the 52-parameter inverse."""
from decimal import Decimal, localcontext
from fractions import Fraction as F
from pathlib import Path
import argparse,json,sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from offline.linear import A,K,L,R,S,U,ALPHA,transfer


def make(mode):
    # A declared manufactured high world. Any admissible gain with the same
    # product gives the identical downstream observations in this model.
    high,gain=F('342.3'),F('.82')
    q=gain*(high-S)
    views=[]
    with localcontext() as c:
        c.prec=30
        for slot in (1,2,3,4):
            _,b,_,d=transfer(slot)
            scale=abs(1000*R*(1+L*d/b))
            radius=Decimal(scale.numerator)/Decimal(scale.denominator)/Decimal(2).sqrt()
            views.append(dict(slot=slot,supported=True,x_um=str(1000*L*K*q/b),y_um='0',bound_um='.01',
                              rms_um=str(radius),rms_bound_um='.01',fraction=str((R/(b*ALPHA))**2),fraction_bound='1e-10'))
    case=dict(origin='manufactured',model='manufactured-linear-v1',units='um_observation_mm_height',
              assumptions_verified=mode!='unknown_calibration',fixed_transfer_and_direction=True,
              bounded_error_includes_systematics=True,gain_bounds=['.75','1.25'],estimate_mm='337.15',views=views)
    if mode in ('registered_fine','registered_coarse'):
        case['estimate_mm']=str(high)
        case['monitor']=dict(kind='registered_preselection',registered_on_minus_off=True,unselected_beam=True,
                             clear_radius_mm='.8',difference_um=str(1000*K*gain*(U-high)),
                             bound_um='.1' if mode=='registered_fine' else '1')
    return case


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['four','registered_fine','registered_coarse','unknown_calibration'])
    print(json.dumps(make(p.parse_args().mode),indent=2))
