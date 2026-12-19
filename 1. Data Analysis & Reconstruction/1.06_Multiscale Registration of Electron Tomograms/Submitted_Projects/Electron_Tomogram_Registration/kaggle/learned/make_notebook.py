"""Build the Kaggle GPU notebook for the learned evidence channel (leave-one-out + final model).

GPU budget: the run is hard-stopped after 2.5 h (`timeout`), results are saved after each fold.
Run:  .venv/bin/python kaggle/learned/make_notebook.py
"""

import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]  # repo root
PKG = ROOT / "src/hackathon_alignment"
JOINT = ROOT / "results/joint_isonet"
HARD_STOP_S = 9000  # 2.5 h

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
c = [md(f"""# Learned evidence channel (GPU)

Two small encoders trained on our own reliable registrations so that template-feature
correlation peaks at the true offset (SiamFC-style). Leave-one-out over the 8 reliable
tomograms, then a final model scored on all 14. Hard stop after {HARD_STOP_S / 3600:.1f} h of runtime.""")]
c.append(code("!pip install -q mrcfile mdocfile\n!nvidia-smi --query-gpu=name,memory.total --format=csv"))
src = {f: (PKG / f).read_text() for f in
       ["__init__.py", "utils.py", "compare.py", "align.py", "report.py", "synthetic.py", "export.py",
        "channels.py", "learned.py"]}
src["__learned_channel__.py"] = (ROOT / "scripts/learned_channel.py").read_text()
c.append(code(
    "import os, sys, json, time\n"
    "T_START = time.time()\n"
    f"SRC = json.loads({json.dumps(json.dumps(src))})\n"
    "os.makedirs('/kaggle/tmp/code/hackathon_alignment', exist_ok=True)\n"
    "for name, text in SRC.items():\n"
    "    path = '/kaggle/tmp/code/learned_channel.py' if name == '__learned_channel__.py' else f'/kaggle/tmp/code/hackathon_alignment/{name}'\n"
    "    open(path, 'w').write(text)\n"
    "os.makedirs('/kaggle/working/joint_isonet', exist_ok=True)\n"
    f"open('/kaggle/working/joint_isonet/results.json', 'w').write({json.dumps((JOINT / 'results.json').read_text())})\n"
    f"open('/kaggle/working/joint_isonet/shared_parameters.json', 'w').write({json.dumps((JOINT / 'shared_parameters.json').read_text())})\n"
    "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"))
c.append(code(r'''# Find the IsoNet tomograms in the v5 output
import mrcfile
hits = []
for root, dirs, files in os.walk('/kaggle/input'):
    hits += [os.path.join(root, f) for f in files if f.endswith('_iter30.mrc')]
med = [p for p in hits if '_40__00Apx' in p]
high = sorted(p for p in hits if '_11__00Apx' in p)
print(len(med), 'medium,', len(high), 'high')
assert len(med) == 1 and len(high) == 14'''))
c.append(code(rf'''# Train + evaluate (line-buffered log, hard stop after {HARD_STOP_S} s)
import subprocess, shlex
cmd = (f'cd /kaggle/tmp/code && timeout {HARD_STOP_S} python -u learned_channel.py --low {{shlex.quote(med[0])}} '
       f'--high {{" ".join(map(shlex.quote, high))}} --joint /kaggle/working/joint_isonet/results.json '
       f'--out /kaggle/working/learned --steps 2000 --device cuda')
p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
with open('/kaggle/working/learned.log', 'w') as log:
    for line in p.stdout:
        if 'eprecat' in line or 'ret = object' in line or 'Instead of' in line:
            continue
        print(line, end='', flush=True)
        log.write(line); log.flush()
p.wait()
print('exit code', p.returncode, '| GPU session time so far: %.1f min' % ((time.time() - T_START) / 60))'''))

nb = nbf.v4.new_notebook()
nb["cells"] = c
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "kaggle/learned/learned_kaggle.ipynb"
nbf.write(nb, out)
nbf.validate(nbf.read(out, as_version=4))
meta = {
    "id": "jonghunlee05/et-multiscale-learned", "title": "et-multiscale-learned",
    "code_file": "learned_kaggle.ipynb", "language": "python", "kernel_type": "notebook",
    "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
    "dataset_sources": [], "competition_sources": [],
    "kernel_sources": ["jonghunlee05/et-multiscale-align"], "model_sources": [],
}
(ROOT / "kaggle/learned/kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("wrote", out, "| gpu:", meta["enable_gpu"], "| private:", meta["is_private"])
