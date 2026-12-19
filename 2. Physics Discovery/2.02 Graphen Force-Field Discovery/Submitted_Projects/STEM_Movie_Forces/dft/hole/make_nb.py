import json, nbformat as nbf
old=nbf.read('g22_qe_both.ipynb',4); setup=old.cells[1].source
helpers=old.cells[2].source.replace("ECUT, ECUTRHO, KPTS = 40, 320, (3, 3, 1)","ECUT, ECUTRHO, KPTS = 40, 320, (2, 2, 1)   # 6x6 cell: same k density as 3x3 in 5x5 (roughly)")
helpers=helpers.replace("system = dict(ecutwfc=ECUT, ecutrho=ECUTRHO, occupations='smearing', smearing='mv', degauss=0.01)",
                        "system = dict(ecutwfc=ECUT, ecutrho=ECUTRHO, occupations='smearing', smearing='mv', degauss=0.02)   # bare edges: more smearing")
helpers=helpers.replace("electrons=dict(conv_thr=1e-6, mixing_beta=0.3)","electrons=dict(conv_thr=1e-6, mixing_beta=0.2, mixing_mode='local-TF', electron_maxstep=300)")
assert "degauss=0.02" in helpers and "local-TF" in helpers
info=json.load(open('hole/hole6_mace.json')); xyz=open('hole/hole6_mace.xyz').read()
md=f"""# 2.2 – DFT (PBE) at a real hole: is MACE right there?
Same test as the pull-off curve on the perfect sheet, now **at a hole edge**: a 6×6 graphene cell with a ~0.9 nm hole (47 atoms, bare edges, Si on the edge, MACE-relaxed; embedded below).
We lift (rigid, +z) **(a) the edge C bonded to Si** and **(b) the edge C farthest from Si** and compare PBE with MACE at identical geometries.
MACE says (a) costs **more** than (b) at 5 Å (+1.09 eV). If PBE agrees, MACE's hole energetics are trustworthy; if not, the hole kick-MD needs another look.

**Runtime:** Colab Pro, **A100 runtime (for its CPU cores)**. Run all. 11 PBE points (spin-polarised), about 10–25 min each → **2–4 h**. Results are saved after every point; you can stop any time after the first few pairs and still have a comparison. Ordered as start, then (a) and (b) at 1 Å, 2 Å, …"""
c_struct=f"""# Structure (MACE-relaxed, from our CPU run) and the MACE curves for the same geometries
import io, json, numpy as np
from ase.io import read
H = read(io.StringIO(r'''{xyz}'''), format='extxyz'); H.pbc = True
INFO = json.loads(r'''{json.dumps(info)}''')
SI, NEAR, FAR, DZ = INFO['SI'], INFO['NEAR'], INFO['FAR'], [1, 2, 3, 4, 5]
print(len(H), 'atoms | Si', SI, H[SI].symbol, '| edge C bonded to Si', NEAR, '| far edge C', FAR, f"({{INFO['dist_far_Si']:.1f}} Å from Si)")
print('MACE (eV, relative to start):', INFO['MACE'])"""
c_run="""# PBE single points, spin-polarised (edge C start with a small moment), saved after each point
import time, re, os
from ase.neighborlist import neighbor_list
i, j = neighbor_list('ij', H, 1.75); deg = np.bincount(i, minlength=len(H))
MAG = [0.5 if (H[k].symbol == 'C' and deg[k] < 3) else 0.0 for k in range(len(H))]
def energy(out):
    e = re.findall(r'!\\s+total energy\\s+=\\s+([-\\d.]+) Ry', open(out).read()); return float(e[-1]) * 13.605693 if e else None
RES = json.load(open('qe_hole_results.json')) if os.path.exists('qe_hole_results.json') else {'start': None, 'near_Si': {}, 'far': {}}
jobs = [('start', None, 0)] + [(lab, k, dz) for dz in DZ for lab, k in (('near_Si', NEAR), ('far', FAR))]
for lab, k, dz in jobs:
    done = RES['start'] if lab == 'start' else RES[lab].get(str(dz))
    if done is not None: continue
    f = H.copy()
    if k is not None: f.positions[k, 2] += dz
    m = list(MAG)
    if k is not None: m[k] = 0.5
    f.set_initial_magnetic_moments(m)
    name = f'h_{lab}_{dz}'; t0 = time.time(); write_pw(name + '.in', f, 'scf', spin=True)
    try: run_pw(name + '.in', name + '.out'); E = energy(name + '.out')
    except RuntimeError: E = None; print(lab, dz, 'did not finish / converge -> skipped')
    if lab == 'start': RES['start'] = E
    else: RES[lab][str(dz)] = E
    json.dump(RES, open('qe_hole_results.json', 'w'), indent=1)
    if E is not None and lab != 'start':
        print(f'{lab:8s} dz {dz} A   PBE {E - RES["start"]:7.3f} eV   MACE {INFO["MACE"][lab][INFO["DZ"].index(dz)]:7.3f} eV   ({(time.time() - t0) / 60:.1f} min)', flush=True)
    else: print(lab, dz, 'E', E, f'({(time.time() - t0) / 60:.1f} min)', flush=True)
print('\\nnear minus far (eV), PBE vs MACE:')
for dz in DZ:
    a, b = RES['near_Si'].get(str(dz)), RES['far'].get(str(dz))
    if a is not None and b is not None:
        print(f'dz {dz}:  PBE {a - b:+.2f}   MACE {INFO["MACE"]["near_Si"][INFO["DZ"].index(dz)] - INFO["MACE"]["far"][INFO["DZ"].index(dz)]:+.2f}')"""
c_dl="""# Download (also fine to run while the loop above is stopped part-way)
from google.colab import files
files.download('qe_hole_results.json')"""
nb=nbf.v4.new_notebook(); nb.cells=[nbf.v4.new_markdown_cell(md),nbf.v4.new_code_cell(setup),nbf.v4.new_code_cell(helpers),nbf.v4.new_code_cell(c_struct),nbf.v4.new_code_cell(c_run),nbf.v4.new_code_cell(c_dl)]
nbf.write(nb,'hole/g22_qe_hole.ipynb'); print('ok')
