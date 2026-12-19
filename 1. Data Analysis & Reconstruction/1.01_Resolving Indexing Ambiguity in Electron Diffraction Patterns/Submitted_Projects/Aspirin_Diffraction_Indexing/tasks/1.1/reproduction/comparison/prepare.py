import sys
from inputs import *
from adapter import ambigator

def geometry(crystals):
    strain=np.median([c['strain'] for c in crystals if c['n_pos']>=14],axis=0)
    ratio=G.CELL[0]/G.CELL[2]
    costs=[]
    for c in crystals:
        m=c['posmatch']
        costs.append(P._ratio_cost((c['U'],c['xy'][m],c['H'][m],[ratio,1/ratio],strain)))
    return np.array(costs),strain

def prepare(out):
    cs,fr,fix,o=inputs()
    costs,strain=geometry(cs)
    sw=costs[:,1]<costs[:,0]
    intensity=np.array([bool(int(r['ac_exchanged'])) for r in fr])
    ad=out/'ambigator'; ad.mkdir()
    ext=ambigator(ad,cs,o)
    np.savez(out/'assignments.npz',costs=costs,strain=strain,geometry=sw,intensity=intensity,ambigator=ext)

if __name__=='__main__': prepare(Path(sys.argv[1]).resolve())
