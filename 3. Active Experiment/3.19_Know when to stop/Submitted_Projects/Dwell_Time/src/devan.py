import json,numpy as np
from scipy.stats import spearmanr
U=json.load(open('multi_dev.json'))+json.load(open('multi_starter.json'))
SPECS=sorted({u['specimen'] for u in U}); SIG=['G0.3','G0.45','G0.65','G1.0']
def fold_pick(view,key_fn_list,train):
    return min(key_fn_list,key=lambda k:np.mean([abs(u[view][k]-u['ref']) for u in train]))
# A: fold-selected 2-class on low and high
for u in U: u['inst']=f"{u['sem'].split()[0]} {u['voltage']//1000}kV"
res=[]
for s in SPECS:
    tr=[u for u in U if u['specimen']!=s]; te=[u for u in U if u['specimen']==s]
    kl=fold_pick('low',SIG,tr); kh=fold_pick('high',SIG,tr)
    dsk=fold_pick('high',['ds_0.3_0.6','ds_0.6_1.0'],tr)
    for u in te:
        u['e_low']=(u['low'][kl]-u['ref'])*100; u['e_high']=(u['high'][kh]-u['ref'])*100; u['e_ds']=(u['high'][dsk]-u['ref'])*100
        u['k']=(kl,kh,dsk)
print('fold picks',{s:[u['k'] for u in U if u['specimen']==s][0] for s in SPECS})
insts=sorted({u['inst'] for u in U})
print(f"{'instrument':16s} n  noise_low noise_high | MAE low  high(2cls)  high(dark&smooth)")
for i in insts:
    g=[u for u in U if u['inst']==i]
    print(f"{i:16s} {len(g):2d}  {np.mean([u['low']['noise'] for u in g]):.3f}    {np.mean([u['high']['noise'] for u in g]):.3f}    | {np.mean([abs(u['e_low']) for u in g]):6.2f}  {np.mean([abs(u['e_high']) for u in g]):6.2f}     {np.mean([abs(u['e_ds']) for u in g]):6.2f}")
mae=lambda key:np.mean([np.mean([abs(u[key]) for u in U if u['specimen']==s]) for s in SPECS])
print(f"ALL (macro over specimens): low {mae('e_low'):.2f}  high {mae('e_high'):.2f}  dark&smooth {mae('e_ds'):.2f}")
# D: which cheap signals predict gain from upgrading to dark&smooth?
for u in U: u['gain']=abs(u['e_low'])-abs(u['e_ds'])
for sig in ['noise','spread','scale']:
    rho,p=spearmanr([u['low'][sig] for u in U],[u['gain'] for u in U]); print(f"gain vs low {sig:6s}: rho {rho:+.2f} p {p:.3g}")
rho,p=spearmanr([u['low']['G0.45']-u['low']['T3_0.45'] for u in U],[u['gain'] for u in U]); print(f"gain vs bracket width: rho {rho:+.2f} p {p:.3g}")
# error predictability: which signals rank |e_low|?
for sig in ['noise','spread','scale']:
    rho,p=spearmanr([u['low'][sig] for u in U],[abs(u['e_low']) for u in U]); print(f"|err_low| vs {sig:6s}: rho {rho:+.2f} p {p:.3g}")
json.dump(U,open('devan.json','w'))
