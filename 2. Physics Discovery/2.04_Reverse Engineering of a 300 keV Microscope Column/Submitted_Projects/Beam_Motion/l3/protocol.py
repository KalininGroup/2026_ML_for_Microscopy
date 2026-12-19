"""Team X3I V3K and J5G schedules. No seed enters the design."""
import numpy as np

L=('c1_lens','c2_lens','c3_lens','mini_condenser','objective_lens','diffraction_lens','intermediate_lens','projector_lens_1','projector_lens_2')
D=('gun_deflector','beam_deflector_upper','beam_deflector_lower','image_deflector_upper','image_deflector_lower')
A='c2_aperture'
Z='z_mm'
LW='half_width_mm'
G='gain'
H='hysteresis'
DG='gain_mT_per_unit'
DR='rotation_deg'
PARAMS=[(n,k) for n in L for k in [Z,LW,G,H]]+[(n,k) for n in D for k in [Z,DG,DR]]+[(A,Z)]
NAMES=['.'.join(p) for p in PARAMS]

def design():
    plan=[]
    def add(tag,lens=None,dipole=None,fall=-1,sample=False,k=90,b=2,ex=None):
        v=[float((lens or {}).get(i,0)) for i in range(9)]
        q=[[float((dipole or {}).get(i,0)),0.] for i in range(5)]
        assert all(0<=t<=2 for t in v) and all(abs(x)<=10 for x,y in q)
        dirs=[-1 if i==fall or val==0 else +1 for i,val in enumerate(v)]
        assert all((d==1 and x>0) or (d==-1 and x<2) for x,d in zip(v,dirs))
        plan.append(dict(tag=tag,lens=v,dipole=q,branch=dirs,specimen=bool(sample),k=(1000.0 if ex is None else k),bin=b,ex=ex))
    # Dose scout. No inference of geometry from absolute current.
    add('dose',ex=1.e-11,b=16)
    add('empty',k=220,b=1)
    for j in range(1,5):
        for d in [8.,-6.5]:add('direct',dipole={j:d},k=130,b=1)
    # Response of projection stages to individual deflectors. Operate one lens at a time.
    for l in range(5,9):
        for j in [3,4,1,2]:
            amp= (2.9 if l==5 else 2.1 if l==6 else 1.65) if j>2 else (1.15 if l<7 else .95)
            for a in ([.31,.54,.81,1.12,1.47,1.80] if j>=3 else [.42,.94,1.34]):
                d=amp*(.7 if a>1.15 else 1.)
                add('projection',{l:a},{j:d})
                if j==3 and a in (.81,1.47):add('echo',{l:a},{j:d},l)
        # A nearly cancelling pair at zero field enhances relative displacement / rotation errors.
        add('null',{l:.66},{3:3.,4:-3.21},k=145)
    for j in [1,2]:
        for x in [.58,1.,1.35,1.60,1.91]:
            add('mini',{3:x},{j:7.8},k=120)
            if x>=1.60:add('echo',{3:x},{j:7.8},3,k=120)
        for x in [.058,.098,.15,.23,.35,.51,.67,.85,1.13]:
            d=min(5.,.55/(x+.015))
            add('objective',{4:x},{j:d})
            if x in (.15,.35,.67):add('echo',{4:x},{j:d},4)
        add('coupled',{4:.15,3:1.63},{j:3.5})
    # Known Au {200} kick, physically anchored at z=900 mm.
    add('au',sample=True,k=190)
    for x in [.032,.061,.086,.105,.129,.150]:
        add('au',{4:x},sample=True,k=210)
    for l in range(5,9):
        for x in ([.11,.185,.25,.31] if l<8 else [.16,.25,.4,.52]):
            add('au',{l:x},sample=True,k=180)
    # C3, gun, source beam. Do not use any normalized transmission for scoring these images.
    for a in [0.,.38,.55,.73,.90,1.13,1.4,1.73]:
        for d in [0.,.5,1.0]:
            if a==d==0: continue
            add('source',{2:a},{0:d},k=155,b=1)
            if a in (.73,1.13,1.73) and d!=.5:add('source_echo',{2:a},{0:d},2,k=155,b=1)
    # Fixed rising references and falling echoes in the monotone high-excitation sector.
    for l in [0,1]:
        for step in [.986,1.,1.014]:
            add('h_reference',{0:1.,1:1.,l:step},b=16,ex=1.e-11)
        add('h_echo',{0:1.,1:1.},fall=l,b=16,ex=1.e-11)
    # Same-branch width scan. Start with a dose scout, then set exposure for each commanded setting.
    for a,b in [(0.,.55),(0.,.95),(0.,1.33),(0.,1.78),(.22,0.),(.63,0.),(.86,0.),(1.18,0.),(1.58,0.),(.75,.65),(.86,1.27),(1.,1.),(1.28,.73),(1.54,1.42)]:
        add('source_dose',{0:a,1:b},b=16,ex=1.e-11)
        add('width',{0:a,1:b},b=1,k=170)
    assert len(plan)==222
    # New probes added after the first 222 shots. No dependence on measured labels.
    # C2 controls the incoming slope at C3. Change it to break the width/gain/z correlation.
    for a,b,cs in [(0.,1.27,[.74,1.32,1.84]),(0.,1.75,[.64,1.24,1.80]),
                   (0.,1.94,[.89,1.75]),(.83,1.21,[.72,1.34,1.89]),(1.2,.68,[.79,1.76])]:
        for c in cs:
            add('source_dose2',{0:a,1:b,2:c},b=16,ex=1.e-11)
            add('width2',{0:a,1:b,2:c},b=1,k=240)
            if c>1.70:
                add('width2_echo',{0:a,1:b,2:c},fall=2,b=1,k=240)
    # Nonlinear gun response with a longer deflection lever than in the prefix.
    for a in (0.,.93,1.52):
        for d in [1.36,1.68]:
            add('gun2',{2:a},{0:d},b=1,k=185)
    # Compare opposite histories for projection without operating near a clipped image.
    for l in [5,6,7,8]:
        for a in ([.37,.48] if l<8 else [.51,.74]):
            d=3.55 if l<8 else 3.22
            add('proj2',{l:a},{1:d},k=145)
            add('echo2',{l:a},{1:d},fall=l,k=145)
    # Pairs of separated lenses add sensitivity to spacings between their field centers.
    for l,k in [(5,6),(5,7),(6,7),(7,8),(6,8)]:
        for v,w in [(.56,.39),(.38,.65)]:
            add('dual',{l:v,k:w},{3:1.65},k=100)
    # Additional direct deflection with objective and mini condenser held on one branch.
    for j in (1,2):
        add('mini2',{3:1.22},{j:9.4},b=1,k=210)
        add('mini2',{3:1.22},{j:9.4},fall=3,b=1,k=210)
    return plan

KEYS = [("c1_lens", "z_mm"), ("c1_lens", "half_width_mm"), ("c1_lens", "gain"), ("c1_lens", "hysteresis"),
        ("c2_lens", "z_mm"), ("c2_lens", "half_width_mm"), ("c2_lens", "gain"), ("c2_lens", "hysteresis"),
        ("c2_aperture", "z_mm"),
        ("c3_lens", "z_mm"), ("c3_lens", "half_width_mm"), ("c3_lens", "gain"), ("c3_lens", "hysteresis")]
LENSES = ("c1_lens", "c2_lens", "c3_lens")       # the C3 field tail reaches the C2-aperture plane: it enters Omega too
EXPOSURE, BINNING = 1e-6, 16                                # the current is all we need: cheapest image


def current_design(n=6):
    """Tuples (c1, c2, c3, d1, d2, d3): excitations and approach direction (+1 from below, -1 from above)."""
    lv = np.linspace(0.5, 1.5, n)
    out = []
    for a in lv:
        for b in lv:
            out.append((float(a), float(b), 1.0, 1, 1, 1))
    for c in (0.5, 0.75, 1.25, 1.5):
        for a, b in [(1.0, 1.0), (0.7, 1.3), (1.3, 0.7)]:
            out.append((a, b, c, 1, 1, 1))
    for a, b, c in [(1.0, 1.0, 1.0), (0.8, 1.2, 0.8), (1.2, 0.8, 1.2), (0.7, 0.7, 1.3), (1.3, 1.3, 0.7)]:
        for d in [(-1, 1, 1), (1, -1, 1), (1, 1, -1), (-1, -1, -1)]:        # hysteresis: same point, other side
            out.append((a, b, c) + d)
    return out



def prior_sigma(key, nominal):
    if key == Z:
        return 2.0
    if key == LW:
        return .15 * nominal[LW]
    if key == DG:
        return .10 * nominal[DG]
    return {G: .05, H: .002, DR: 5.0}[key]


def prior(nominal):
    means, sd = [], []
    for element, key in PARAMS:
        row = nominal[element]
        means.append(0.0 if key == H else row[key])
        sd.append(prior_sigma(key, row))
    return np.asarray(means, float), np.asarray(sd, float), np.asarray(sd, float)
