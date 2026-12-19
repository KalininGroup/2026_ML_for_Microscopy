"""Set B: the same physics with one quantity at a time outside the ranges of the trainings. Ranges read in lever_sim.py, train.py (joint method) and in the colleague's simulate (0842d56):
ringing period 14-60 samples (his 28-50), Q 5-200 (his 5-80), exponent 1-2.3 (both), compliance of the sample / of the lever up to 60 (his 30), free tip up to 65 % of the stroke below the surface,
decay length of the attraction up to 8 nm (his 0.3-3, longer in a part), white noise up to 0.3 nm (his relative to the stroke, up to about 1.5 %)."""
import numpy as np
KINDS = ('slow ringing', 'fast ringing', 'strong damping', 'strong noise', 'very soft', 'deep contact', 'steep law', 'long-range pull')
lu = lambda r, a, b: float(np.exp(r.uniform(np.log(a), np.log(b))))


def change(kind, c, tgt, r, L):
    e = {}
    if kind in KINDS[:2]:
        per = lu(r, 75, 120) if kind == 'slow ringing' else lu(r, 7, 11); s = per / c['period']; c['cv'] *= s; c['ct'] *= s; c['period'] = per * r.uniform(.98, 1.02); e['period'] = per
    elif kind == 'strong damping': c['Q1'] = lu(r, 1.2, 3.5); c['Q2'] = lu(r, 3, 10)
    elif kind == 'strong noise': e['noise'] = (lu(r, 3, 6) if L['nraw'] == 612 else lu(r, .4, 1.)) / float(np.median(L['sd']))
    elif kind == 'very soft': c['E'] = lu(r, .005, .05) * (1 if L['nraw'] == 612 else 3); c['W'] *= .2; c['cv'] *= .1; e['depth'] = r.uniform(.3, .6)
    elif kind == 'deep contact': e['depth'] = r.uniform(.70, .88); c['E'] = lu(r, 1, 15) * (1 if L['nraw'] == 612 else 3)
    elif kind == 'steep law': c.update(law='graded', mg=r.uniform(1.2, 2.), dg=lu(r, 5, 50))
    elif kind == 'long-range pull': c['zeta'] = lu(r, 15, 40)
    return c, tgt, e
