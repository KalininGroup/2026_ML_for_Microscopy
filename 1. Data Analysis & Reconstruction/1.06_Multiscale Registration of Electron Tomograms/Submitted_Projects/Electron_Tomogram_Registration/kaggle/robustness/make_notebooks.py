"""Build the two Kaggle robustness notebooks: joint fit on the raw and on the deconvolved
high-mag reconstructions (vs the same medium-mag IsoNet volume), compared with the IsoNet
joint fit. Same settings as the IsoNet joint fit, so differences come from the reconstruction.

Run:  .venv/bin/python kaggle/robustness/make_notebooks.py
"""

import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]  # repo root
PKG = ROOT / "src/hackathon_alignment"
FREE = ROOT / "results/v5_free_isonet/results.json"
REFERENCE = ROOT / "results/joint_isonet/results.json"
N_WORKERS = 4
# zenodo stream fallback patterns (same as the v5 notebook)
WANTS = {
    "raw": r"warp_selected_tiltseries/.*/reconstruction/G04_L15_ts_\d+_11__00Apx\.mrc$",
    "deconv": r"warp_selected_tiltseries/.*/reconstruction/deconv/.*\.mrc$",
}

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
src = {f: (PKG / f).read_text() for f in
       ["__init__.py", "utils.py", "compare.py", "align.py", "report.py", "synthetic.py", "export.py"]}
src["__run_joint_fit__.py"] = (ROOT / "scripts/run_joint_fit.py").read_text()


def build(kind: str) -> None:
    c = [md(f"""# Robustness check: joint fit on the **{kind}** high-mag reconstructions (CPU only)

Same medium-mag reference (IsoNet), same shared parameters (from the IsoNet free fits,
leave-one-out by tilt series), same settings as the IsoNet joint fit. If the registration is
right, the positions should agree with the IsoNet joint fit to within its precision.""")]
    c.append(code("!pip install -q mrcfile mdocfile\n!which zstd || (apt-get -qq update && apt-get -qq install -y zstd) > /dev/null 2>&1"))
    c.append(code(
        "import os, sys, json\n"
        f"SRC = json.loads({json.dumps(json.dumps(src))})\n"
        "os.makedirs('/kaggle/tmp/code/hackathon_alignment', exist_ok=True)\n"
        "for name, text in SRC.items():\n"
        "    path = '/kaggle/tmp/code/run_joint_fit.py' if name == '__run_joint_fit__.py' else f'/kaggle/tmp/code/hackathon_alignment/{name}'\n"
        "    open(path, 'w').write(text)\n"
        f"open('/kaggle/working/free_results.json', 'w').write({json.dumps(FREE.read_text())})\n"
        f"open('/kaggle/working/reference_results.json', 'w').write({json.dumps(REFERENCE.read_text())})\n"
        "print('package, free results and IsoNet reference written')"))
    c.append(code(rf'''# 1. Find the tomograms in the v5 output (high_{kind}/, medium_isonet/), else stream from Zenodo
import glob, mrcfile, subprocess, tarfile, re, time, shutil, signal
KIND = {kind!r}

def readable(p):
    try:
        with mrcfile.open(p, header_only=True, permissive=True) as m:
            return m.header.nx > 0
    except Exception as e:
        print('  unreadable:', p, type(e).__name__, e)
        return False

hits = []
for root, dirs, files in os.walk('/kaggle/input'):
    hits += [os.path.join(root, f) for f in files if f.endswith('.mrc')]
med = [p for p in hits if '/medium_isonet/' in p and readable(p)]
high = sorted(p for p in hits if f'/high_{{KIND}}/' in p and readable(p))
print(f'from v5 output: {{len(med)}} medium, {{len(high)}} high_{{KIND}}')
if len(med) != 1 or len(high) != 14:
    print('-> streaming from Zenodo instead')
    DATA = '/kaggle/working/data'
    ARCH = {{
        'medium': ('24981332', '20261103_VC001_TS_IsonetProcessed_NJ_G04_L15_MediumMag.tar.zst',
                   {{'medium_isonet': (r'corrected_tomos/.*_iter30\.mrc$', 1)}}),
        'high': ('24986409', '20261103_VC001_TS_IsonetProcessed_NJ_G04_L15_HighMag.tar.zst',
                 {{f'high_{{KIND}}': ({WANTS[kind]!r}, 14)}}),
    }}
    def fetch(name):
        rec, fname, wants = ARCH[name]
        url = f'https://zenodo.org/records/{{rec}}/files/{{fname}}?download=1'
        p = subprocess.Popen(f'curl -fsSL --retry 5 -A curl/8 "{{url}}" | zstd -dc', shell=True,
                             stdout=subprocess.PIPE, start_new_session=True)
        got, t0 = {{k: 0 for k in wants}}, time.time()
        tf = tarfile.open(fileobj=p.stdout, mode='r|')
        for m in tf:
            if m.isfile():
                for k, (rx, n) in wants.items():
                    if got[k] < n and re.search(rx, m.name):
                        os.makedirs(f'{{DATA}}/{{k}}', exist_ok=True)
                        with tf.extractfile(m) as s, open(f'{{DATA}}/{{k}}/{{os.path.basename(m.name)}}', 'wb') as d:
                            shutil.copyfileobj(s, d, 16 << 20)
                        got[k] += 1
                        print(f'[{{name}}] {{time.time()-t0:5.0f}}s {{k}} {{got[k]}}/{{n}}', flush=True)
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
    med = sorted(glob.glob(f'{{DATA}}/medium_isonet/*.mrc'))
    high = sorted(glob.glob(f'{{DATA}}/high_{{KIND}}/*.mrc'))
assert len(med) == 1 and len(high) == 14, (med, high)
print(med[0]); print(*high, sep='\n')'''))
    c.append(code(rf'''# 2. Joint fit, split over {N_WORKERS} CPU processes
import shlex
OUT = f'/kaggle/working/results/joint_{{KIND}}_high_to_medium'
groups = [high[i::{N_WORKERS}] for i in range({N_WORKERS})]
procs = []
for i, g in enumerate(groups):
    cmd = (f'cd /kaggle/tmp/code && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 '
           f'python -u run_joint_fit.py --low {{shlex.quote(med[0])}} --high {{" ".join(map(shlex.quote, g))}} '
           f'--free-results /kaggle/working/free_results.json --reference /kaggle/working/reference_results.json '
           f'--out {{OUT}}/part{{i}} --restarts 4 > /kaggle/working/joint_part{{i}}.log 2>&1')
    procs.append(subprocess.Popen(cmd, shell=True))
t0 = time.time()
while any(p.poll() is None for p in procs):
    time.sleep(120)
    print(f'{{(time.time()-t0)/60:5.1f}} min: {{len(glob.glob(f"{{OUT}}/part*/*.png"))}}/14 done', flush=True)
print('exit codes', [p.returncode for p in procs])
for i in range({N_WORKERS}):
    print(f'---- part{{i}} log (tail)'); print(''.join(open(f'/kaggle/working/joint_part{{i}}.log').readlines()[-25:]))'''))
    c.append(code(r'''# 3. Merge and compare with the IsoNet joint fit
import pandas as pd
merged, frames = {}, []
for part in sorted(glob.glob(f'{OUT}/part*')):
    if os.path.exists(f'{part}/results.json'):
        merged |= json.load(open(f'{part}/results.json'))
    if os.path.exists(f'{part}/summary.csv'):
        frames.append(pd.read_csv(f'{part}/summary.csv', index_col=0))
    for f in glob.glob(f'{part}/*.png'):
        shutil.move(f, OUT)
json.dump(merged, open(f'{OUT}/results.json', 'w'), indent=2)
df = pd.concat(frames).sort_index()
df.to_csv(f'{OUT}/summary.csv')
pd.set_option('display.width', 250)
print(df[['reliability', 'reference_reliability', 'ncc', 'candidate_margin', 'stability_median_nm',
          'vs_reference_nm']].round(2).to_string())'''))
    nb = nbf.v4.new_notebook()
    nb["cells"] = c
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    d = ROOT / "kaggle/robustness" / kind
    d.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, d / f"robust_{kind}.ipynb")
    nbf.validate(nbf.read(d / f"robust_{kind}.ipynb", as_version=4))
    meta = {
        "id": f"jonghunlee05/et-multiscale-robust-{kind}", "title": f"et-multiscale-robust-{kind}",
        "code_file": f"robust_{kind}.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [],
        "kernel_sources": ["jonghunlee05/et-multiscale-align"], "model_sources": [],
    }
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print("wrote", d, "| gpu:", meta["enable_gpu"], "| private:", meta["is_private"])


for kind in WANTS:
    build(kind)
