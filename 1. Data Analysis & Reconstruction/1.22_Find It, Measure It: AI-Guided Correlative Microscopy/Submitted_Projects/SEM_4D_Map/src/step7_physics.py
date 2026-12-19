"""First-principles prediction of which channel can see which contrast, checked against the measured data.
BSE: Reuter fit eta(Z) + Castaing mass-fraction rule.  Electron range: Kanaya-Okayama.  EDS: element lines present."""
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
plt.rcParams.update({'font.family':['Arial','Liberation Sans'],'font.size':20})
A={'H':1.008,'Li':6.94,'C':12.011,'O':15.999,'F':18.998,'Al':26.98,'Si':28.086,'Mn':54.938,'Co':58.933,'Ni':58.693,'Cu':63.546,'Zn':65.38,'Nb':92.906,'Sn':118.71}
Z={'H':1,'Li':3,'C':6,'O':8,'F':9,'Al':13,'Si':14,'Mn':25,'Co':27,'Ni':28,'Cu':29,'Zn':30,'Nb':41,'Sn':50}
def eta(z): return max(0.0,-0.0254+0.016*z-1.86e-4*z**2+8.3e-7*z**3)   # Reuter (1972), normal incidence; ~0 for H
def wt(formula):  # {'C':8,'H':8} atoms -> mass fractions
    m={e:n*A[e] for e,n in formula.items()}; s=sum(m.values()); return {e:v/s for e,v in m.items()}
def eta_mix(w): return sum(f*eta(Z[e]) for e,f in w.items())
def zbar(w): return sum(f*Z[e] for e,f in w.items())
def ko_range_um(w,rho,E_keV):  # Kanaya-Okayama with mass-weighted A and Z
    Ab=sum(f*A[e] for e,f in w.items()); Zb=zbar(w); return 0.0276*Ab*E_keV**1.67/(Zb**0.889*rho)
phases={
 'Brass alpha (Cu-35Zn wt%, assumed)':({'Cu':0.65,'Zn':0.35},8.45),
 'Brass beta (Cu-45Zn wt%, assumed)':({'Cu':0.55,'Zn':0.45},8.35),
 'Cu matrix':({'Cu':1.0},8.96),
 'Nb3Sn filament':(wt({'Nb':3,'Sn':1}),8.9),
 'PS (C8H8)n':(wt({'C':8,'H':8}),1.05),
 'LDPE (CH2)n':(wt({'C':1,'H':2}),0.92),
 'Si substrate':({'Si':1.0},2.33),
 'NMC622':(wt({'Li':1,'Ni':0.6,'Mn':0.2,'Co':0.2,'O':2}),4.7),
 'Carbon black':({'C':1.0},1.9),
 'PTFE (CF2)n':(wt({'C':1,'F':2}),2.2),
}
props={k:dict(Zbar=round(zbar(w),2),eta=round(eta_mix(w),4),R15_um=round(ko_range_um(w,r,15),3),R7p5_um=round(ko_range_um(w,r,7.5),3)) for k,(w,r) in phases.items()}
def pair(a,b): ea,eb=props[a]['eta'],props[b]['eta']; return (eb-ea)/ea*100   # % BSE contrast of b relative to a

# ---------- measured BSE contrast and per-pixel noise ----------
B=np.load('brass_maps.npz'); S=B['S']; ph=B['phase'].astype(bool); cls=B['cls']
flat=np.isin(cls,[0,1]); er=lambda m: ndi.binary_erosion(m,iterations=6)
def meas(S,a,b,flat):
    ca=np.median(S[er(a&flat)]); cb=np.median(S[er(b&flat)])
    noise=np.std((S-ndi.gaussian_filter(S,3))[flat])/np.median(S[flat])*100
    return (cb-ca)/ca*100, noise
brass_meas,brass_noise=meas(S,~ph,ph,flat)            # beta (Zn-rich) relative to alpha
P=np.load('poly_maps.npz'); Sp=P['S']; pc=P['cls']; va=P['va']
poly_meas,poly_noise=meas(Sp,(pc==0)&va,(pc==1)&va,np.isin(pc,[0,1])&va)   # LDPE-like relative to PS-like
rows=[
 dict(sample='Brass',pair='beta vs alpha (Zn-rich vs Cu-rich)',kV=15,pred_bse_pct=pair('Brass alpha (Cu-35Zn wt%, assumed)','Brass beta (Cu-45Zn wt%, assumed)'),meas_bse_pct=brass_meas,noise_pct=brass_noise,
      eds='Cu and Zn lines both present; ratio differs -> EDS separates',verdict_pred='BSE: invisible (below noise); EDS: yes'),
 dict(sample='Nb3Sn wire',pair='Nb3Sn filament vs Cu matrix',kV=None,pred_bse_pct=pair('Cu matrix','Nb3Sn filament'),meas_bse_pct=None,noise_pct=None,
      eds='Nb, Sn only in filaments -> EDS separates',verdict_pred='BSE: strong; EDS: yes; SE mixed with ~160 nm polishing step'),
 dict(sample='PS/LDPE polymer',pair='LDPE vs PS',kV=7.5,pred_bse_pct=pair('PS (C8H8)n','LDPE (CH2)n'),meas_bse_pct=poly_meas,noise_pct=poly_noise,
      eds='Both C + H only; H invisible to EDS -> EDS cannot separate',verdict_pred='BSE: weak but visible after averaging; EDS: no'),
 dict(sample='Battery electrode (example)',pair='PTFE vs carbon black',kV=None,pred_bse_pct=pair('Carbon black','PTFE (CF2)n'),meas_bse_pct=None,noise_pct=None,
      eds='F only in PTFE -> EDS F map separates',verdict_pred='BSE: strong; EDS: yes (F)'),
 dict(sample='Battery electrode (example)',pair='NMC622 vs carbon black',kV=None,pred_bse_pct=pair('Carbon black','NMC622'),meas_bse_pct=None,noise_pct=None,
      eds='Ni, Mn, Co, O only in NMC',verdict_pred='BSE: very strong; EDS: yes'),
]
for r in rows:
    for k in ('pred_bse_pct','meas_bse_pct','noise_pct'):
        if r[k] is not None: r[k]=round(float(r[k]),2)
# polymer EDS: does a 15 kV beam stay in the film? film thickness unknown -> compare range with plausible thicknesses
info=dict(properties=props,comparisons=rows,
  polymer_eds_note=f"KO range at 15 kV: PS {props['PS (C8H8)n']['R15_um']} um, LDPE {props['LDPE (CH2)n']['R15_um']} um. Any film thinner than this lets the beam reach Si, consistent with 78% Si counts in the EDS spectrum; at 7.5 kV (BSD) the range is {props['PS (C8H8)n']['R7p5_um']} um and BSE leave from roughly the top third of it, so BSD samples the polymer more than EDS does.",
  assumptions=["Brass phase compositions are typical alpha/beta values, not measured (EDS is uncalibrated).","Reuter fit is for elements; H is set to eta=0.","Measured contrast = median BSD sum difference between phases in flat regions; noise = per-pixel high-pass std."])
json.dump(info,open('physics_predictions.json','w'),indent=1)
print(json.dumps(rows,indent=1)); print(info['polymer_eds_note'])
for k,v in props.items(): print(f'{k:38s} Zbar={v["Zbar"]:5.2f} eta={v["eta"]:.4f} R15={v["R15_um"]:.2f}um R7.5={v["R7p5_um"]:.2f}um')
