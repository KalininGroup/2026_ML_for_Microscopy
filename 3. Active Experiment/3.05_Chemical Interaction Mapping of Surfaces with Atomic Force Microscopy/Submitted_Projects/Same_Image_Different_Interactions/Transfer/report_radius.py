"""Post-score corollary. No new acquisitions, decoder weights, candidate shapes or decision rules.
Measure retention of the original positive report under downstream additive perturbations.
All dot products use exact binary reports, subtracted as rational numbers.
"""
from fractions import Fraction as F
from pathlib import Path
import sys
if not __debug__:
    raise RuntimeError('Requires assertions')
sys.path.insert(0,str(Path(__file__).resolve().parent))
from judge import read, ROOT, header
from certificate import U,KAPPA,EPS,weights,sequence,load_loss,score,MIN_GAIN
from settings import HEIGHTS
from intervals import I
from route import plan


def exact_values(folder,key):
    arm=key.split('-')[1]
    hits={z:{} for z in HEIGHTS[arm]}
    raw=read(folder/key/'raw.json')['raw']
    for t,p in zip(plan(arm),raw[1:],strict=True):
        if t['kind']=='science_terminal':
            hits[t['xyz'][2]][int(F(t['xyz'][0]))]=F.from_float(p['frequency_shift_hz'])
    return [d[4]-d[-4] for d in hits.values()]


def analyze(folder,key,row):
    arm=key.split('-')[1]
    band=row['decision']
    y=exact_values(folder,key)
    assert score(arm,y)['proposal']==band
    # This 20 mHz perturbation is applied only at decoder input after admission.
    # The nominal profile remains feasible and excludes an opposite conclusion.
    delta=F('.020')
    assert row['admitted'] and F(row['receiver']['max_pair_Hz_le'])+delta<EPS
    if band=='WITHHOLD':
        assert row['truth']=='middle'
        return
    candidates=[]
    for (b,params,d),c,q in zip(sequence(),weights(arm),load_loss(arm),strict=True):
        if b!=band:
            continue
        slack=sum(ci*yi for ci,yi in zip(c,y,strict=True))-KAPPA*(q+U*MIN_GAIN)
        assert slack>0
        if sum(map(abs,c)):
            candidates.append((slack/sum(map(abs,c)),params,d,c))
    threshold,params,d,coeff=min(candidates)
    # At the threshold, equality at the limiting row breaks the strict rule.
    boundary=[yi-threshold*((v>0)-(v<0)) for yi,v in zip(y,coeff,strict=True)]
    assert score(arm,boundary)['proposal']!=band
    print(key,'strict call retention radius, mHz',I(threshold*1000).as_str(6))
    if threshold<=delta:
        print('  active comparison',params,d,coeff)
        shifted=[yi-delta*((v>0)-(v<0)) for yi,v in zip(y,coeff,strict=True)]
        result=score(arm,shifted)
        assert result['proposal']=='WITHHOLD'
        print('  20 mHz unfavorable downstream perturbation',result)


if __name__=='__main__':
    header()
    folder=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ROOT/'records'
    for key,row in read(folder/'result.json')['rows'].items():
        analyze(folder,key,row)
