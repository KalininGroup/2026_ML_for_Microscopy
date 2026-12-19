"""Adapter refusal tests using only the newly exported manufactured fixture."""
import tempfile,json,copy,sys,os
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from offline.records import read_json,unpack,support
from offline.positions import measure
from observability import assess
original=read_json(root/'examples'/'measurement-template.json')
commands=[r['control'] for r in original['frames']]
def process(value):
    return support(unpack(value,commands))
def denied(name,method):
    try:
        method()
    except ValueError as exc:
        pass
        return
    raise RuntimeError('Expected refusal '+name)

def mutation(keys,value):
    test=copy.deepcopy(original)
    data=test
    for k in keys[:-1]:data=data[k]
    data[keys[-1]]=value
    return test

for patch,value in [
    (['units','xy_r_det'],'m'),(['instrument'],'../other'),(['origin'],'hardware'),
    (['geometry'],'modified'),(['single_session'],False),(['history_checked'],False),
    (['calibration_checked'],False),(['truth'],{}),(['frames'],original['frames'][:-1]),
    (['frames',6],original['frames'][5]),(['frames',2,'quality'],'bad'),
    (['frames',4,'control','sign'],True),(['frames',3,'meta','pixel_size_m'],.056),
    (['frames',2,'meta','exposure_s'],.13),(['frames',2,'meta','beam_current_A'],1.),
    (['frames',2,'meta','budget_used'],3.),(['frames',2,'meta','cost'],0.),
    (['frames',3,'pixels'],0),(['frames',4,'x'],float('inf')),
    (['frames',3,'r'],-1),(['frames',34,'det','satellite'],.5),
    (['frames',34,'det'],None),(['frames',1,'det'],{}),(['frames',27,'intensity'],0)]:
    denied('.'.join(map(str,patch)),lambda:process(mutation(patch,value)))

changed=copy.deepcopy(original)
anchor=changed['frames'][28]
for k in ('beam_current_A','electrons'):anchor['meta'][k]*=.97
anchor['intensity']*=.97
denied('normalization current even after charge adjustment',lambda:process(changed))
changes=copy.deepcopy(original)
for j in range(4):
    row=changes['frames'][98+j]
    for key in ('x','y','r'):del row[key]
    row.update(pixels=0,intensity=0)
    if j==3:denied('no accepted centroids',lambda:process(changes))
    else:
        result=process(changes)
        assert result['limited'] and result['eligible_gun_slots']==list(range(j+2,5))
        pass

with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)/'input.json'
    for value in ['{"v":1,"v":1}','{"v":NaN}','{"v":Infinity}']:
        p.write_text(value)
        denied('duplicate or nonfinite',lambda:read_json(p))
    csv=root/'examples/positions.csv'
    lines=csv.read_text().splitlines()
    full=measure(csv,3,'10')
    p.write_text('\n'.join([lines[0]]+list(reversed(lines[1:]))))
    assert full==measure(p,3,'10')
    denied('planned-count mismatch',lambda:measure(p,4,'10'))
    p.write_text('\n'.join(lines[:-1]))
    denied('incomplete return',lambda:measure(p,3,'10'))
    p.write_text(csv.read_text().replace('f04,target,up,1,2','f04,target,up,6.1,0'))
    assert len(measure(p,3,'10')['warnings'])==2
    print('Repeated coordinates and repeated reference flagged. Ordering invariant.')
    monitor=read_json(root/'examples/registered_fine.json',parse_float=str)
    for key,value in [('kind','downstream'),('unselected_beam',False),('clear_radius_mm','.1'),
                      ('bound_um','-1'),('registered_on_minus_off',False)]:
        changed=copy.deepcopy(monitor)
        changed['monitor'][key]=value
        denied(key,lambda:assess(changed))
    for key,value in [('slot',2),('x_um',-2),('y_um',2),('rms_um',.1),('fraction',.5),('supported',False)]:
        changed=copy.deepcopy(monitor)
        changed['views'][0][key]=value
        denied(key,lambda:assess(changed))
    print('Manufactured acceptance and refusal checks passed.')
