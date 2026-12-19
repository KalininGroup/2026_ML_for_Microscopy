"""Run the same structures/metrics as the Colab notebook with calculators that need no GPU (Tersoff, xTB)."""
import json, sys, time, numpy as np, nbformat
nb = nbformat.read('g22_mlip_v1.ipynb', as_version=4)
src = '\n'.join(nb.cells[i].source for i in (4, 5)) + '\n' + nb.cells[7].source.split('UR = {}')[0]
hdr = """import numpy as np
from ase.build import graphene
from ase.optimize import FIRE
from ase.neighborlist import neighbor_list
from ase.constraints import FixBondLength
from ase.geometry import find_mic
"""
exec(hdr + src)
