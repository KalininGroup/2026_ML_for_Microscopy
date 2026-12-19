import json, nbformat as nbf
env_src=open('env/env_models.py').read()
head=env_src.split("res=dict(model=name")[0].split("name=sys.argv[1];")[0]
helpers=env_src.split("calc=calc_of(name)")[1].split("res=dict(model=name")[0]
lift_src=open('lift/lift.py').read().split("if __name__=='__main__':")[0]
patches=json.load(open('lift/patches.json'))
md="""# 2.2 – overnight run: GFN2-xTB in four Si environments + 3-D lifting of STEM patches
**Runtime:** Runtime → Change runtime type → **A100** (used for its 12 CPU cores; xTB does not use the GPU). Then **Run all**.
At the start Colab asks to connect Google Drive: allow it. Every result is written to `MyDrive/g22_colab/` as soon as it exists, so nothing is lost if the runtime stops overnight.
- Part A (~1–2 h): Si in the lattice, next to a hole, as a bonded pair, and on a hole edge; relaxed from two starting heights (keep the lower energy); projected Si–C/C–C and the Si–C bond-stretch law (Morse r₀, k), same as our MACE/CHGNet/classical runs.
- Part B (~1–2 h): 3-D lifting — x, y fixed at the measured STEM positions, heights relaxed with xTB; Si height, 3-D Si–C, and the in-plane force left on the Si site (10 patches per environment).
"""
c_drive="""from google.colab import drive
drive.mount('/content/drive')
import os; OUT = '/content/drive/MyDrive/g22_colab'; os.makedirs(OUT, exist_ok=True); print('results go to', OUT)"""
c_inst="""!pip -q install ase tblite 2>&1 | tail -2
import os, subprocess
NCPU = int(subprocess.run('nproc', shell=True, capture_output=True, text=True).stdout); os.environ['OMP_NUM_THREADS'] = str(NCPU); os.environ['OMP_STACKSIZE'] = '1G'
try:
    import tblite.ase; print('tblite OK, CPUs', NCPU)
except Exception as e:
    print('pip tblite failed -> conda-forge', e)
    !wget -qO- https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba
    !./bin/micromamba create -y -q -p /content/tbenv -c conda-forge python=3.11 tblite-python ase scipy
    raise SystemExit('Installed in /content/tbenv: switch to it is not possible in this kernel; please tell Claude')"""
c_setup="""import sys, json, time, numpy as np
from tblite.ase import TBLite
name = 'xTB'
def calc_of(n): return TBLite(method='GFN2-xTB', verbosity=0)
calc = calc_of(name)
"""+head.split("from scipy.optimize import curve_fit")[0]+"from scipy.optimize import curve_fit\n"+helpers+"""
print('xTB lattice constant %.4f A, C-C %.4f A' % (a, acc))"""
c_A="""# Part A: four environments, two starting heights each (keep the lower energy)
def build(env, h0):
    if env == 'lattice Si-C3':
        g = sheet(); c = g.cell[0]/2 + g.cell[1]/2; si = int(np.argmin(np.linalg.norm((g.positions - c)[:, :2], axis=1))); sis = [si]
    elif env == 'Si pair (Si-Si bonded), 3-fold':
        g = sheet(); c = g.cell[0]/2 + g.cell[1]/2; si = int(np.argmin(np.linalg.norm((g.positions - c)[:, :2], axis=1)))
        i, j = neighbor_list('ij', g, 1.2 * acc); sis = [si, int(j[i == si][0])]
    else:
        g, cen = hole(); i, j = neighbor_list('ij', g, 1.2 * acc); d = np.bincount(i, minlength=len(g)); P = g.positions; edge = np.nonzero(d == 2)[0]
        nbs = lambda k: [int(jj) for ii, jj in zip(i, j) if ii == k]
        cand = [k for k in edge if any(n in edge for n in nbs(k))] if 'edge' in env else [k for k in range(len(g)) if d[k] == 3 and any(n in edge for n in nbs(k))]
        sis = [min(cand, key=lambda k: (P[k] - cen)[1] ** 2 - (P[k] - cen)[0])]
    setsi(g, sis)
    for k in sis: g.positions[k, 2] += h0 - 0.3
    relax(g); return g, sis
RESA = json.load(open(f'{OUT}/env_xTB.json')) if os.path.exists(f'{OUT}/env_xTB.json') else {'model': 'xTB', 'a': a}
for env in ['lattice Si-C3', '3-fold Si one row from a hole', 'Si pair (Si-Si bonded), 3-fold', 'hole edge, 2-fold']:
    if env in RESA and 'law_SiC' in RESA[env]: continue
    t0 = time.time(); best = None
    for h0 in (0.3, 1.0):
        g, sis = build(env, h0); E = g.get_potential_energy()
        if best is None or E < best[0]: best = (E, g, sis, h0)
    E, g, sis, h0 = best; si = sis[0]
    r, nC, ref = ratio(g, si); sy = np.array(g.get_chemical_symbols()); i, j, d = neighbor_list('ijd', g, 2.15)
    c1 = int([jj for ii, jj in zip(i, j) if ii == si and sy[jj] == 'C'][0])
    out = dict(SiC_over_CC=r, n_C_bonded=nC, start_height=h0, Si_height_A=round(float(g.positions[si, 2] - np.median(g.positions[:, 2])), 3), law_SiC=law(g, si, c1))
    if len(sis) == 2:
        out['SiSi_over_CC'] = round(float(np.linalg.norm(g.get_distance(si, sis[1], mic=True, vector=True)[:2]) / ref), 4); out['law_SiSi'] = law(g, si, sis[1])
    RESA[env] = out; json.dump(RESA, open(f'{OUT}/env_xTB.json', 'w'), indent=1)
    print(env, {k: v for k, v in out.items() if not isinstance(v, dict)}, {k: {kk: vv for kk, vv in v.items() if kk in ('r0_A', 'k_eV_A2')} for k, v in out.items() if isinstance(v, dict)}, f'{(time.time() - t0) / 60:.1f} min', flush=True)"""
c_B=lift_src+"""
# Part B: 3-D lifting, 10 patches per environment
PT = json.loads(r'''"""+json.dumps(patches)+"""''')
RESB = json.load(open(f'{OUT}/lift_xTB.json')) if os.path.exists(f'{OUT}/lift_xTB.json') else {'model': 'xTB', 'acc': acc}
for env, pts in PT.items():
    RESB.setdefault(env, [])
    for pt in pts[:10]:
        if any(x.get('frame') == pt['frame'] and x.get('site') == pt['site'] for x in RESB[env]): continue
        t0 = time.time()
        try: res = lift_one(pt, calc, acc)
        except Exception as ex: res = dict(error=repr(ex))
        res.update(frame=pt['frame'], site=pt['site']); RESB[env].append(res)
        json.dump(RESB, open(f'{OUT}/lift_xTB.json', 'w'), indent=1)
        print(env, res, f'{time.time() - t0:.0f} s', flush=True)
print('ALL DONE')"""
nb=nbf.v4.new_notebook(); nb.cells=[nbf.v4.new_markdown_cell(md)]+[nbf.v4.new_code_cell(c) for c in (c_drive,c_inst,c_setup,c_A,c_B)]
nb.metadata['colab']={'machine_shape':'hm'}; nb.metadata['accelerator']='GPU'
nbf.write(nb,'lift/g22_xtb_overnight.ipynb'); print('ok')
