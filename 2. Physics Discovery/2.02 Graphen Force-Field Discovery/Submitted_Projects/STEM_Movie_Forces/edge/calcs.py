def calc_of(n):
    if n=='MACE':
        from mace.calculators import mace_mp; return mace_mp(model='medium',default_dtype='float64',device='cpu')
    if n=='CHGNet':
        from chgnet.model.dynamics import CHGNetCalculator; return CHGNetCalculator(use_device='cpu')
    if n=='xTB':
        from tblite.ase import TBLite; return TBLite(method='GFN2-xTB',verbosity=0)
    from ase.calculators.tersoff import Tersoff
    return Tersoff.from_lammps({'Tersoff':'SiC.tersoff','EA':'SiC.erhart-albe.tersoff'}[n])
