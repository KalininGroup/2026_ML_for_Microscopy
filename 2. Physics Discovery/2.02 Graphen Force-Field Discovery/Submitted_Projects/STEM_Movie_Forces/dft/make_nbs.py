import nbformat as nbf
common = open('common.py').read()
setup = r'''# 1. Install Quantum ESPRESSO (apt build), ASE, MACE; download pseudopotentials (pslibrary 1.0.0, PBE)
!apt-get -qq update > /dev/null && apt-get -qq install -y quantum-espresso > /dev/null
!pip -q install ase mace-torch
import os, subprocess
os.makedirs('pseudo', exist_ok=True)
for f in ['C.pbe-n-kjpaw_psl.1.0.0.UPF', 'Si.pbe-n-rrkjus_psl.1.0.0.UPF']:
    if not os.path.exists(f'pseudo/{f}'):
        subprocess.run(['wget', '-q', '-O', f'pseudo/{f}', f'https://pseudopotentials.quantum-espresso.org/upf_files/{f}'], check=True)
    print(f, os.path.getsize(f'pseudo/{f}'), 'bytes |', open(f'pseudo/{f}').read(300).splitlines()[0:2])
print(subprocess.run('which pw.x; nproc', shell=True, capture_output=True, text=True).stdout)
NP = int(subprocess.run('nproc', shell=True, capture_output=True, text=True).stdout)
def run_pw(inp, out):
    r = subprocess.run(f'mpirun --allow-run-as-root -np {NP} pw.x -in {inp} > {out}', shell=True)
    txt = open(out).read()
    if 'JOB DONE' not in txt: print(txt[-3000:]); raise RuntimeError(f'pw.x failed for {inp}')
'''
mace = r'''from mace.calculators import mace_mp
import torch
MACE = mace_mp(model='medium', default_dtype='float64', device='cuda' if torch.cuda.is_available() else 'cpu')
'''
# ---------------- notebook 1: relax ----------------
nb = nbf.v4.new_notebook(); C = []
C.append(nbf.v4.new_markdown_cell("""# 2.2 DFT check ①: Si in graphene relaxed with PBE (Quantum ESPRESSO) vs MACE, same 5×5 cell

Measures the same quantities as the hackathon analysis: projected Si–C / C–C, Si height, 3-D Si–C and the first-ring C–C change.
Data: projected Si–C / C–C = 1.105 ± 0.008, first ring +0.9 %. MACE (larger cell): 1.108, first ring about −3 %.

**Runtime:** CPU runtime is enough (pw.x does not use the GPU here). Expect roughly 1–3 h on the free 2-core runtime; keep the tab open.
Settings are at the top of the helper cell (ECUT, KPTS). Results are written to `qe_relax_results.json` after each step."""))
C.append(nbf.v4.new_code_cell(setup)); C.append(nbf.v4.new_code_cell(common)); C.append(nbf.v4.new_code_cell(mace))
C.append(nbf.v4.new_code_cell(r'''# 2. MACE relax of the same cell (fast) -> also the starting point for DFT
import json
from ase.optimize import FIRE
at, SI = si_graphene()
m = at.copy(); m.calc = MACE; FIRE(m, logfile=None).run(fmax=0.01, steps=2000)
res = {'cell': '5x5, a = %.3f A, vacuum 24 A' % A_PBE, 'MACE_5x5': metrics(m, SI)}
json.dump(res, open('qe_relax_results.json', 'w'), indent=1); print(res)
from ase.io import write; write('mace_relaxed.xyz', m)'''))
C.append(nbf.v4.new_code_cell(r'''# 3. PBE relax (starts from the MACE geometry)
start = m.copy(); start.calc = None
write_pw('relax.in', start, 'relax')
import time; t0 = time.time()
run_pw('relax.in', 'relax.out')
from ase.io import read
d = read('relax.out', format='espresso-out', index=-1)
res['PBE_5x5'] = metrics(d, SI); res['PBE_minutes'] = round((time.time() - t0) / 60, 1)
json.dump(res, open('qe_relax_results.json', 'w'), indent=1); write('pbe_relaxed.xyz', d)
print(json.dumps(res, indent=1))'''))
C.append(nbf.v4.new_code_cell(r'''# 4. Table + download
import pandas as pd
df = pd.DataFrame({k: v for k, v in res.items() if isinstance(v, dict)}).T
df.loc['STEM data'] = {'ratio_proj': 1.105, 'ring1_change_pct': 0.9}
print(df[['ratio_proj', 'si_height', 'sic_3d', 'ring1_change_pct']].round(3))
from google.colab import files
for f in ['qe_relax_results.json', 'pbe_relaxed.xyz', 'mace_relaxed.xyz', 'relax.out']: files.download(f)'''))
nb.cells = C; nbf.write(nb, 'g22_qe_relax.ipynb')
# ---------------- notebook 2: pull-off scan ----------------
nb = nbf.v4.new_notebook(); C = []
C.append(nbf.v4.new_markdown_cell("""# 2.2 DFT check ②: pulling the C next to Si off the sheet — PBE vs MACE on identical geometries

Why: in beam-kick MD, MACE lets a C kicked toward the Si side at 15–16.5 eV escape, while published DFT-MD recaptures it.
Here the C is moved straight up (toward the Si side, +z) in steps, all other atoms frozen at the MACE-relaxed positions, and both methods give the energy of the *same* structures.
If MACE's curve flattens too early (MACE ignores atoms beyond 6 Å), its pull-off energy is too low.

Spin-polarised PBE (the pulled C carries a starting moment). Roughly 1–2 h on the free 2-core runtime; partial results are saved after every point."""))
C.append(nbf.v4.new_code_cell(setup)); C.append(nbf.v4.new_code_cell(common)); C.append(nbf.v4.new_code_cell(mace))
C.append(nbf.v4.new_code_cell(r'''# 2. Geometries: MACE-relaxed cell, C neighbour of Si pulled up by dz (rigid scan)
import json, numpy as np
from ase.optimize import FIRE
at, SI = si_graphene()
m = at.copy(); m.calc = MACE; FIRE(m, logfile=None).run(fmax=0.01, steps=2000)
KC = si_neighbours(m, SI)[0]
DZ = [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0]
frames = []
for dz in DZ:
    f = m.copy(); f.calc = None; f.positions[KC, 2] += dz; frames.append(f)
res = {'KC': KC, 'SI': SI, 'dz': DZ, 'MACE': [], 'PBE': []}
for f in frames:
    g = f.copy(); g.calc = MACE; res['MACE'].append(float(g.get_potential_energy()))
json.dump(res, open('qe_pull_results.json', 'w'), indent=1)
print('MACE E - E0 (eV):', np.round(np.array(res['MACE']) - res['MACE'][0], 2))'''))
C.append(nbf.v4.new_code_cell(r'''# 3. PBE single points (spin-polarised), saved after each point
import time
for k, (dz, f) in enumerate(zip(DZ, frames)):
    if k < len(res['PBE']): continue
    mag = [0.0] * len(f); mag[KC] = 0.5; f.set_initial_magnetic_moments(mag)
    t0 = time.time(); write_pw(f'scf_{k}.in', f, 'scf', spin=True); run_pw(f'scf_{k}.in', f'scf_{k}.out')
    from ase.io import read
    E = float(read(f'scf_{k}.out', format='espresso-out').get_potential_energy()); res['PBE'].append(E)
    json.dump(res, open('qe_pull_results.json', 'w'), indent=1)
    print(f'dz {dz:4.1f} A  PBE E-E0 {E - res["PBE"][0]:7.3f} eV  MACE E-E0 {res["MACE"][k] - res["MACE"][0]:7.3f} eV  ({(time.time() - t0) / 60:.1f} min)')'''))
C.append(nbf.v4.new_code_cell(r'''# 4. Figure + download
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 18})
n = len(res['PBE']); dz = np.array(DZ[:n])
fig, ax = plt.subplots(figsize=(10, 7))
ax.plot(dz, np.array(res['PBE']) - res['PBE'][0], 'o-', lw=3, ms=10, color='k', label='PBE (spin-polarised)')
ax.plot(DZ, np.array(res['MACE']) - res['MACE'][0], 's--', lw=3, ms=9, color='tab:blue', label='MACE-MP-0')
ax.axvline(6.0, color='0.6', ls=':'); ax.text(6.05, ax.get_ylim()[0] + 0.5, 'MACE cutoff 6 Å', color='0.4', fontsize=14)
ax.set_xlabel('C pulled up toward the Si side (Å)'); ax.set_ylabel('energy relative to start (eV)')
ax.set_title('Pulling the C next to Si off the sheet (rigid scan)'); ax.legend(loc='lower right', frameon=False)
plt.tight_layout(); plt.savefig('g22_pull_curve.png', dpi=120); plt.show()
from google.colab import files
for f in ['qe_pull_results.json', 'g22_pull_curve.png']: files.download(f)'''))
nb.cells = C; nbf.write(nb, 'g22_qe_pull.ipynb')
print('ok')
