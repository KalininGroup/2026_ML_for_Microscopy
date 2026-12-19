"""Modular camera boundary update, with propagation confined to the upstream optics."""
from pathlib import Path
import numpy as np
import sys,json
from .update import refresh
from .protocol import ROOT,read,save
from .pipeline import report,validate,digest
from .upper import COLS
def cut(source,out,reads):
    n=np.load(source/'ratio.npz');e=np.load(out/'edge.npz')
    t=n['t'].copy();C=n['C'].copy()
    # The downstream moment model uses an approximate disk radius. An upstream
    # aperture correction need not imply a downstream displacement. Keep its
    # marginal and discard cross-block covariance for this modular diagnostic.
    other=np.setdiff1d(np.arange(52),COLS)
    t[COLS]=e['t'][COLS]
    C[np.ix_(COLS,COLS)]=e['C'][np.ix_(COLS,COLS)]
    C[np.ix_(COLS,other)]=0.; C[np.ix_(other,COLS)]=0.
    np.savez(out/'cut.npz',t=t,C=C)
    save(out/'cut.json',report(t,C,reads))
