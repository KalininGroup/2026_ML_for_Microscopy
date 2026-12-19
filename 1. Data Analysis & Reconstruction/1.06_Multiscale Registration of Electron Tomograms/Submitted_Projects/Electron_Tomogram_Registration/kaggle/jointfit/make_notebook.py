"""Build the Kaggle joint-fit notebook (embeds our package + the free-fit results).

Run from anywhere:  .venv/bin/python kaggle/jointfit/make_notebook.py
"""

import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]  # repo root
REPO = ROOT
PKG = REPO / "src/hackathon_alignment"
FREE = ROOT / "results/v5_free_isonet/results.json"
N_WORKERS = 4

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
c = []
c.append(md("""# Joint fit: high mag → medium mag (IsoNet), CPU only

Every high-mag tomogram was taken with the same microscope settings, so rotation and scale
relative to the medium-mag tomogram should be shared. We estimate them from the confident
independent fits (run v5, leave-one-out per tomogram), then re-align every tomogram as a
position search with rotation/scale held near the shared values, and report reliability.

Data: read from the output of `et-multiscale-align` (v5); if that cannot be read, stream the
IsoNet tomograms from Zenodo again (stops early, ~30 min)."""))
c.append(code("!pip install -q mrcfile mdocfile\n!which zstd || (apt-get -qq update && apt-get -qq install -y zstd) > /dev/null 2>&1"))

src = {f: (PKG / f).read_text() for f in
       ["__init__.py", "utils.py", "compare.py", "align.py", "report.py", "synthetic.py"]}
src["__run_joint_fit__.py"] = (REPO / "scripts/run_joint_fit.py").read_text()
c.append(code(
    "# Write our package, the joint-fit script and the free-fit results (embedded from the local repo)\n"
    "import os, sys, json\n"
    f"SRC = json.loads({json.dumps(json.dumps(src))})\n"
    "os.makedirs('/kaggle/tmp/code/hackathon_alignment', exist_ok=True)\n"
    "for name, text in SRC.items():\n"
    "    path = '/kaggle/tmp/code/run_joint_fit.py' if name == '__run_joint_fit__.py' else f'/kaggle/tmp/code/hackathon_alignment/{name}'\n"
    "    open(path, 'w').write(text)\n"
    f"open('/kaggle/working/free_results.json', 'w').write({json.dumps(FREE.read_text())})\n"
    "sys.path.insert(0, '/kaggle/tmp/code')\n"
    "import hackathon_alignment.align as A; print('package OK', hasattr(A, 'align_volumes_constrained'))"))

c.append(code(r'''# 1. Find the tomograms: first in the v5 output, otherwise stream them from Zenodo
import glob, mrcfile, subprocess, tarfile, re, time, shutil, signal

def readable(p):
    try:
        with mrcfile.open(p, header_only=True, permissive=True) as m:
            return m.header.nx > 0
    except Exception as e:
        print('  unreadable:', p, type(e).__name__, e)
        return False

def find():
    hits = []
    for root, dirs, files in os.walk('/kaggle/input'):
        hits += [os.path.join(root, f) for f in files if f.endswith('_iter30.mrc')]
    med = [p for p in hits if '_40__00Apx' in p and readable(p)]
    high = sorted(p for p in hits if '_11__00Apx' in p and readable(p))
    return med, high

med, high = find()
print(f'from v5 output: {len(med)} medium, {len(high)} high')
if len(med) != 1 or len(high) != 14:
    print('-> streaming from Zenodo instead')
    DATA = '/kaggle/working/data'
    ARCH = {
        'medium': ('24981332', '20261103_VC001_TS_IsonetProcessed_NJ_G04_L15_MediumMag.tar.zst',
                   {'medium_isonet': (r'corrected_tomos/.*_iter30\.mrc$', 1)}),
        'high': ('24986409', '20261103_VC001_TS_IsonetProcessed_NJ_G04_L15_HighMag.tar.zst',
                 {'high_isonet': (r'^HighMag/warp_tiltseries/reconstruction/corrected_tomos/.*_iter30\.mrc$', 14)}),
    }
    def fetch(name):
        rec, fname, wants = ARCH[name]
        url = f'https://zenodo.org/records/{rec}/files/{fname}?download=1'
        p = subprocess.Popen(f'curl -fsSL --retry 5 -A curl/8 "{url}" | zstd -dc', shell=True,
                             stdout=subprocess.PIPE, start_new_session=True)
        got, t0 = {k: 0 for k in wants}, time.time()
        tf = tarfile.open(fileobj=p.stdout, mode='r|')
        for m in tf:
            if m.isfile():
                for k, (rx, n) in wants.items():
                    if got[k] < n and re.search(rx, m.name):
                        os.makedirs(f'{DATA}/{k}', exist_ok=True)
                        with tf.extractfile(m) as s, open(f'{DATA}/{k}/{os.path.basename(m.name)}', 'wb') as d:
                            shutil.copyfileobj(s, d, 16 << 20)
                        got[k] += 1
                        print(f'[{name}] {time.time()-t0:5.0f}s {k} {got[k]}/{n}', flush=True)
                        break
            if all(got[k] >= n for k, (_, n) in wants.items()):
                break
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        return got
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as ex:
        print(dict(zip(ARCH, ex.map(fetch, ARCH))))
    med = sorted(glob.glob(f'{DATA}/medium_isonet/*.mrc'))
    high = sorted(glob.glob(f'{DATA}/high_isonet/*.mrc'))
assert len(med) == 1 and len(high) == 14, (med, high)
print(med[0]); print(*high, sep='\n')'''))

c.append(code(rf'''# 2. Joint fit, split over {N_WORKERS} CPU processes (each handles some tomograms)
import shlex
OUT = '/kaggle/working/results/joint_isonet_high_to_medium'
groups = [high[i::{N_WORKERS}] for i in range({N_WORKERS})]
procs = []
for i, g in enumerate(groups):
    cmd = (f'cd /kaggle/tmp/code && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 '
           f'python -u run_joint_fit.py --low {{shlex.quote(med[0])}} --high {{" ".join(map(shlex.quote, g))}} '
           f'--free-results /kaggle/working/free_results.json --out {{OUT}}/part{{i}} --restarts 4 '
           f'> /kaggle/working/joint_part{{i}}.log 2>&1')
    procs.append(subprocess.Popen(cmd, shell=True))
t0 = time.time()
while any(p.poll() is None for p in procs):
    time.sleep(120)
    done = len(glob.glob(f"{{OUT}}/part*/*.png"))
    print(f'{{(time.time()-t0)/60:5.1f}} min: {{done}}/14 tomograms done', flush=True)
print('exit codes', [p.returncode for p in procs])
for i in range({N_WORKERS}):
    print(f'---- part{{i}} log (tail)'); print(''.join(open(f'/kaggle/working/joint_part{{i}}.log').readlines()[-25:]))'''))

c.append(code(r'''# 3. Merge the parts and summarise
import pandas as pd
merged, frames = {}, []
for part in sorted(glob.glob(f'{OUT}/part*')):
    if os.path.exists(f'{part}/results.json'):
        merged |= json.load(open(f'{part}/results.json'))
    if os.path.exists(f'{part}/summary.csv'):
        frames.append(pd.read_csv(f'{part}/summary.csv', index_col=0))
    for f in glob.glob(f'{part}/*.png'):
        shutil.move(f, OUT)
shutil.copy(glob.glob(f'{OUT}/part*/shared_parameters.json')[0], OUT)
json.dump(merged, open(f'{OUT}/results.json', 'w'), indent=2)
df = pd.concat(frames).sort_index()
df.to_csv(f'{OUT}/summary.csv')
pd.set_option('display.width', 250)
print(json.load(open(f'{OUT}/shared_parameters.json')))
print(df.round(3).to_string())
print(df['reliability'].value_counts().to_string())'''))

nb = nbf.v4.new_notebook()
nb["cells"] = c
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "kaggle/jointfit/jointfit_kaggle.ipynb"
nbf.write(nb, out)
nbf.validate(nbf.read(out, as_version=4))
meta = {
    "id": "jonghunlee05/et-multiscale-jointfit", "title": "et-multiscale-jointfit",
    "code_file": "jointfit_kaggle.ipynb", "language": "python", "kernel_type": "notebook",
    "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
    "dataset_sources": [], "competition_sources": [],
    "kernel_sources": ["jonghunlee05/et-multiscale-align"], "model_sources": [],
}
(ROOT / "kaggle/jointfit/kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("wrote", out, "| gpu:", meta["enable_gpu"], "| private:", meta["is_private"])
