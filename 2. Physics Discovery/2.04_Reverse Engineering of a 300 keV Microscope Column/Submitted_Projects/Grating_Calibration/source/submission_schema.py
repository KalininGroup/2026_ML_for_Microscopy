"""Strict official L1 output shape; contains no hidden-instance information."""
import math

LENSES=('diffraction_lens','intermediate_lens','projector_lens_1','projector_lens_2')
DEFLECTORS=('image_deflector_upper','image_deflector_lower')
EXPECTED={name:{'z_mm','half_width_mm','gain'} for name in LENSES}
EXPECTED.update({name:{'z_mm','gain_mT_per_unit','rotation_deg'} for name in DEFLECTORS})

def validate_submission(data):
    if data.get('level')!='L1':raise ValueError('Expected L1')
    if not isinstance(data.get('seed'),int):raise ValueError('A supplied/documented integer job seed label is required')
    if not isinstance(data.get('team'),str) or not data['team'].strip():raise ValueError('A team label is required')
    count=data.get('acquisitions')
    if type(count) is not int or count<0 or count>3000:raise ValueError('Invalid acquisition count')
    est=data.get('estimates',{})
    if set(est)!=set(EXPECTED):raise ValueError('Expected all six L1 elements')
    labels=data.get('identifiability',{})
    expected_labels=set()
    for name,params in EXPECTED.items():
        if set(est[name])!=params:raise ValueError('Missing/extra parameter')
        for key in params:
            pair=est[name][key]
            if not isinstance(pair,list) or len(pair)!=2:raise ValueError('Expected [value, one_sigma]')
            if not all(isinstance(x,(int,float)) and math.isfinite(x) for x in pair) or pair[1]<=0:
                raise ValueError('Nonfinite estimate or nonpositive sigma')
            label=name+'.'+key;expected_labels.add(label)
            if labels.get(label) not in {'well','coarse','not'}:raise ValueError('Invalid identifiability label')
    if set(labels)!=expected_labels:raise ValueError('Expected exactly 18 verdicts')
    return True
