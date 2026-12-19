"""Build the Kaggle export notebook: aligned 3D volumes (MRC) + transforms from the joint fit.

Needs the joint-fit results locally (results/joint_isonet/results.json); they are embedded.
Run:  .venv/bin/python kaggle/export/make_notebook.py
"""

import json
import os
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]  # repo root
REPO = ROOT
PKG = REPO / "src/hackathon_alignment"
RESULTS = Path(os.environ.get("JOINT_RESULTS", ROOT / "results/joint_isonet/results.json"))

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
c = [md("""# Export aligned 3D volumes (CPU only)

For each of the 14 high-mag tomograms, using the joint-fit transforms:
* `low_in_high_frame/` medium-mag volume resampled onto the high-mag grid (11 Å, same shape)
* `high_in_low_frame/` high-mag tomogram at 40 Å, cropped to its footprint, MRC origin set
* `mosaic_low_frame.mrc` + `mosaic_labels.mrc`: medium-mag volume with the tomograms pasted in
* `transforms.json`: matrices in voxels and Angstrom""")]
c.append(code("!pip install -q mrcfile mdocfile\n!which zstd || (apt-get -qq update && apt-get -qq install -y zstd) > /dev/null 2>&1"))
src = {f: (PKG / f).read_text() for f in
       ["__init__.py", "utils.py", "compare.py", "align.py", "report.py", "synthetic.py", "export.py"]}
src["__export_aligned__.py"] = (REPO / "scripts/export_aligned.py").read_text()
c.append(code(
    "import os, sys, json\n"
    f"SRC = json.loads({json.dumps(json.dumps(src))})\n"
    "os.makedirs('/kaggle/tmp/code/hackathon_alignment', exist_ok=True)\n"
    "for name, text in SRC.items():\n"
    "    path = '/kaggle/tmp/code/export_aligned.py' if name == '__export_aligned__.py' else f'/kaggle/tmp/code/hackathon_alignment/{name}'\n"
    "    open(path, 'w').write(text)\n"
    f"open('/kaggle/working/joint_results.json', 'w').write({json.dumps(RESULTS.read_text())})\n"
    "print('package + joint results written')"))
# same "find the tomograms in the v5 output, else stream from Zenodo" cell as the joint-fit notebook
jf = nbf.read(ROOT / "kaggle/jointfit/jointfit_kaggle.ipynb", as_version=4)
c.append(code(next(cell.source for cell in jf.cells if cell.source.startswith("# 1. Find the tomograms"))))
c.append(code(r'''# 2. Export
import shlex
cmd = (f'set -o pipefail; cd /kaggle/tmp/code && python -u export_aligned.py --low {shlex.quote(med[0])} '
       f'--high {" ".join(map(shlex.quote, high))} --results /kaggle/working/joint_results.json '
       f'--out /kaggle/working/aligned 2>&1 | grep -v -e Deprecation -e "ret = object" -e "Instead of changing"')
assert subprocess.run(cmd, shell=True, executable='/bin/bash').returncode == 0
!du -sh /kaggle/working/aligned /kaggle/working/aligned/*'''))
c.append(code(r'''# 3. Quick look: central slice of the mosaic and labels
import mrcfile, numpy as np, matplotlib.pyplot as plt
with mrcfile.mmap('/kaggle/working/aligned/mosaic_low_frame.mrc') as m, mrcfile.mmap('/kaggle/working/aligned/mosaic_labels.mrc') as l:
    lab = np.asarray(l.data).max(0)
    z = int(np.median(np.nonzero(np.asarray(l.data).any((1, 2)))[0]))
    sl = np.asarray(m.data[max(0, z - 3):z + 4]).mean(0)
fig, ax = plt.subplots(1, 2, figsize=(16, 8))
lo, hi = np.percentile(sl, [1, 99])
ax[0].imshow(sl, cmap='gray', vmin=lo, vmax=hi); ax[0].set_title(f'mosaic, z = {z} (7-slice average)')
ax[1].imshow(np.ma.masked_equal(lab, 0), cmap='tab20'); ax[1].set_title('footprints (label = tomogram)')
for a in ax: a.axis('off')
plt.tight_layout(); plt.savefig('/kaggle/working/aligned/mosaic_preview.png', dpi=100)'''))

nb = nbf.v4.new_notebook()
nb["cells"] = c
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "kaggle/export/export_kaggle.ipynb"
nbf.write(nb, out)
nbf.validate(nbf.read(out, as_version=4))
meta = {
    "id": "jonghunlee05/et-multiscale-export", "title": "et-multiscale-export",
    "code_file": "export_kaggle.ipynb", "language": "python", "kernel_type": "notebook",
    "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
    "dataset_sources": [], "competition_sources": [],
    "kernel_sources": ["jonghunlee05/et-multiscale-align"], "model_sources": [],
}
(ROOT / "kaggle/export/kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("wrote", out, "| gpu:", meta["enable_gpu"], "| private:", meta["is_private"])
