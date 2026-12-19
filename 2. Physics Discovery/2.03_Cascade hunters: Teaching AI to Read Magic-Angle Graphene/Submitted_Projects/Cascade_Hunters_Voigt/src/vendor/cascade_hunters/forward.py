"""Forward model of the STM measurement: theory cascade -> what a microscope would record.

Thin re-export of the generator used to build the pseudo-experiments (copied from tbg-ipt, MIT).
    from cascade_hunters.forward import make_pseudo, params_for, PROFILES, LEVELS, Grid, nuisance_off
    p = params_for(PROFILES["miscalibrated"], LEVELS["medium"], rng, jitter=(0.7, 1.3))
    pe = make_pseudo(load_theory(name), p, Grid.like("wong2020-low"), rng, max_nu_gap=0.151)
"""
from ._pseudoexp import TheoryCascade, Grid, make_pseudo, nuisance_off, sample_params, DEFAULT_PRIOR, broaden
from ._pseudo_set import FAMILIES, PROFILES, LEVELS, params_for, DV
