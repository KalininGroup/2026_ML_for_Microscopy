import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, warnings
warnings.filterwarnings('ignore')
from pymatgen.core import Structure, Lattice
from pymatgen.analysis.structure_matcher import StructureMatcher
def to_struct(L,A,els,frac):
    return Structure(Lattice.from_parameters(L[0],L[1],L[2],A[0],A[1],A[2]),els,np.array(frac),coords_are_cartesian=False)
_SM=StructureMatcher(ltol=0.35,stol=0.7,angle_tol=12,primitive_cell=False,scale=False,attempt_supercell=False)
def rmsd_A(pred,true):
    """RMS displacement in Å (pymatgen normalized rms * (V/n)^(1/3) of true cell); None if no match."""
    try: r=_SM.get_rms_dist(pred,true)
    except Exception: return None
    if r is None: return None
    return r[0]*(true.volume/len(true))**(1/3), r[0], r[1]*(true.volume/len(true))**(1/3)
