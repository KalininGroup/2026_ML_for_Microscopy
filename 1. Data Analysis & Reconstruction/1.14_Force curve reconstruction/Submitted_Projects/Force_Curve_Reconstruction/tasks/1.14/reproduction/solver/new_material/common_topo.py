def topo():
    from lib import np; from nsdata import load
    T=load("Forward")["topo_m"][:70]          # DEV rows only
    x=np.arange(100); return np.concatenate([t-np.polyval(np.polyfit(x,t,1),x) for t in T])
