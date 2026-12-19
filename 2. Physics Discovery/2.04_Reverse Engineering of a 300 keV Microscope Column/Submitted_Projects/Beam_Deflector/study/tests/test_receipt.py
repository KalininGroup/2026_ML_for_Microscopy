"""Constructed accounting and shape checks only. No solver launch, queries or data."""
import ast,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from receipt import audit,public,prior_sigma

def example():
    keys,nom=public()
    p=dict(team='fixture-only',level='L3',seed=0,images=102,acquisitions=51.,seconds=55.25,estimates={},identifiability={})
    info=dict(level='L3',seed=0,acquisitions=102,budget_used=51.,elapsed_s=55.4,budget=3000,time_limit_s=5400.)
    for el,props in keys.items():
        p['estimates'][el]={key:[nom[el].get(key,0.),prior_sigma(key,nom[el])] for key in props}
        p['identifiability'].update({el+'.'+k:'not' for k in props})
    return p,info
def run():
    if not __debug__:raise RuntimeError('Use assertions.')
    text=(ROOT/'solve.py').read_text()
    tree=ast.parse(text)
    options={n.args[0].value for n in ast.walk(tree) if isinstance(n,ast.Call) and getattr(n.func,'attr',None)=='add_argument'}
    assert {'--team','--url','--level','--seed','--out'}<=options
    functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
    scope={'math':math}
    exec(compile(ast.Module([functions['cost'],functions['prior_sigma']],type_ignores=[]),'pinned-arithmetic','exec'),scope)
    assert scope['cost'](.00013,4)*102==51
    keys,nom=public()
    for el,fields in keys.items():
        for k in fields:assert scope['prior_sigma'](k,nom[el])==prior_sigma(k,nom[el])
    def check(p,q,status=0):
        return audit(p,q,status,'fixture-only',0)
    def deny(p,q,status=0):
        try:check(p,q,status)
        except ValueError:return
        raise AssertionError('Expected refusal')
    p,q=example()
    deny(p,q)
    pair=p['estimates']['gun_deflector']['z_mm']
    key='gun_deflector.z_mm'
    for s,label in ((math.nextafter(.2,0.),'well'),(.2,'coarse'),(math.nextafter(1.,0.),'coarse'),(1.,'not')):
        pair[1]=s
        p['identifiability'][key]=label
        assert check(p,q)['parameters']==52
    deny(p,q,1)
    variants=[('acquisitions',103),('acquisitions',51),('acquisitions',102.),('budget_used',50.5),
              ('budget_used',None),('elapsed_s',55.),('elapsed_s',5400.1),('budget',49),('level','L1'),('seed',1)]
    for k,v in variants:deny(p,{**q,k:v})
    deny(p,{k:v for k,v in q.items() if k!='budget_used'})
    for k,v in [('acquisitions',102),('seconds',float('inf')),('images',101),('images',True),
                ('identifiability',{}),('estimates',{}),('team','wrong')]:
        deny({**p,k:v},q)
    for v in (0.,float('nan'),-2,False,None):pair[1]=v;deny(p,q)
    print('Verified 52 prior scales, CLI options, acquisition units, class boundaries and receipt refusals.')
if __name__=='__main__':run()
