import nbformat as nbf
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# ML for Microscopy Hackathon 3: team starter (Colab)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FreeedericSchubert/michack3-team/blob/main/colab/team_starter.ipynb)

This notebook is the shared starting point for the team:

1. Sets up the environment: abTEM and ASE, using the GPU if the runtime has one.
2. Optionally connects a shared Google Drive folder for team data.
3. Builds a single-atom catalyst (SAC) model in graphene, M–N$_x$C$_{4-x}$ in a double vacancy.
4. Simulates HAADF/MAADF-STEM images with abTEM, including dose noise.
5. Generates a small labelled image dataset for ML: images, atom positions and species.
6. Links to the digital twins.

**Runtime:** *Runtime → Change runtime type → T4 GPU* is about 10–50× faster than the CPU.

### Key dates (Berlin time)
| What | When |
|---|---|
| Challenges + Miro board | Dec 14 |
| Opening (Zoom) | Dec 15, 15:00 |
| Hacking starts | Dec 15, 16:30 |
| Organiser support | daily 15:00–23:00 |
| **Submission deadline** | **Dec 18, 05:59** (Dec 17, 23:59 EST) |

**Submission:** a ~2 min video, a 1–2 page summary, and open code (GitHub). All code, data and results must be open.
Site: https://kaliningroup.github.io/mic_hackathon_3/"""),
md("## 1. Setup"),
code("""import os, sys, importlib.util
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB and importlib.util.find_spec("abtem") is None:
    !pip install -q "abtem>=1.0.12" ase

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import abtem
from ase import Atoms
from ase.build import graphene

try:
    import cupy
    GPU = cupy.cuda.runtime.getDeviceCount() > 0
except Exception:
    GPU = False
abtem.config.set({"device": "gpu" if GPU else "cpu"})
if not GPU:
    abtem.config.set({"num_workers": 4, "scheduler": "threads"})

# QUICK = small, fast settings (for testing); set False for real runs
QUICK = os.environ.get("MICHACK_QUICK", "0") == "1"
print(f"Colab: {IN_COLAB} | abTEM {abtem.__version__} | device: {'GPU' if GPU else 'CPU'} | QUICK: {QUICK}")"""),
md("""## 2. Shared team folder (optional)

Make one folder in Google Drive, e.g. `MicHack3`, share it with the team, and have everyone *Add shortcut to My Drive*.
Results then land in the same place for everyone. Skip this cell to work in the temporary `/content/out`."""),
code("""USE_DRIVE = False   # set True to save into the shared Drive folder

if IN_COLAB and USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = "/content/drive/MyDrive/MicHack3"
else:
    OUT = "/content/out" if IN_COLAB else "out"
os.makedirs(OUT, exist_ok=True)
print("saving to", OUT)"""),
md("""## 3. SAC model: M–N$_x$C$_{4-x}$ in a graphene double vacancy

The model is built from ideal graphene and is **not relaxed**. For relaxed DFT structures, upload any ASE-readable
file (xyz, extxyz, cif, QE output, …) in the next cell instead. Only upload data that the team may make public."""),
code("""def sac_model(metal="Co", n_N=3, size=20.0, seed=0):
    \"\"\"Orthogonal graphene sheet (~size x size A) with a double vacancy in the centre; the 4 dangling C become
    n_N N + (4 - n_N) C, and the metal atom sits in the vacancy centre (planar, unrelaxed).\"\"\"
    g = abtem.orthogonalize_cell(graphene(a=2.46, vacuum=2.0))
    nx, ny = (int(np.ceil(size / L)) for L in g.cell.diagonal()[:2])
    g = g * (nx, ny, 1)
    pos, centre = g.positions[:, :2], g.cell.diagonal()[:2] / 2
    i = np.argmin(np.linalg.norm(pos - centre, axis=1))
    d = np.linalg.norm(pos - pos[i], axis=1); d[i] = np.inf
    j = np.argmin(d)                                        # its nearest neighbour: the C-C pair to remove
    mid = (pos[i] + pos[j]) / 2
    edge = [k for k in range(len(g)) if k not in (i, j) and
            min(np.linalg.norm(pos[k] - pos[i]), np.linalg.norm(pos[k] - pos[j])) < 1.6]
    assert len(edge) == 4, edge
    rng = np.random.default_rng(seed)
    syms = np.array(g.get_chemical_symbols(), dtype=object)
    syms[rng.choice(edge, n_N, replace=False)] = "N"
    g.set_chemical_symbols(list(syms))
    del g[[i, j]]
    g += Atoms(metal, positions=[[*mid, 0.0]])
    g.translate([*(centre - mid), 0]); g.wrap()
    g.center(axis=2, vacuum=4.0)
    return g

atoms = sac_model("Co", n_N=3, size=12.0 if QUICK else 20.0)
print(atoms.get_chemical_formula(), atoms.cell.diagonal().round(2))
abtem.show_atoms(atoms, legend=True);"""),
code("""# Optional: use your own structure instead (last frame is taken; the cell must be orthogonal or orthogonalisable)
UPLOAD = False
if UPLOAD and IN_COLAB:
    from google.colab import files
    from ase.io import read
    name = next(iter(files.upload()))
    atoms = abtem.orthogonalize_cell(read(name, index=-1))
    atoms.center(axis=2, vacuum=4.0)
    print(atoms.get_chemical_formula())"""),
md("""## 4. HAADF / MAADF-STEM simulation

Default settings: 60 kV, aberration-corrected probe (30 mrad, Cs = 0), HAADF 80–200 mrad and MAADF 40–80 mrad.
Frozen phonons model thermal diffuse scattering; a finite source size and Poisson noise at a given dose make the
images look like experiment. HAADF intensity scales roughly as Z$^{1.7}$, so the metal is bright, while N and C
differ by only about 30 %."""),
code("""def simulate(atoms, kv=60, alpha=30, fp=8, window=12.0, source=0.4, pixel=0.1, defocus=0.0):
    \"\"\"Clean HAADF and MAADF images (abTEM Images) of a window x window A scan around the cell centre.\"\"\"
    model = abtem.FrozenPhonons(atoms, num_configs=fp, sigmas=0.08, seed=1) if fp else atoms
    pot = abtem.Potential(model, sampling=0.05, slice_thickness=1.0, projection="infinite")
    probe = abtem.Probe(energy=kv * 1e3, semiangle_cutoff=alpha, Cs=0, defocus=defocus)
    probe.grid.match(pot)
    c, w = atoms.cell.diagonal()[:2] / 2, window / 2
    scan = abtem.GridScan(start=c - w, end=c + w, sampling=probe.aperture.nyquist_sampling)
    det = [abtem.AnnularDetector(80, 200), abtem.AnnularDetector(40, 80)]
    haadf, maadf = probe.scan(pot, scan=scan, detectors=det).compute(progress_bar=False)
    f = lambda im: im.interpolate(pixel).gaussian_filter(source)
    return f(haadf), f(maadf)

def noisy(img, dose, seed=0):
    return img.poisson_noise(dose_per_area=dose, seed=seed)

def show(imgs, titles):
    fig, ax = plt.subplots(1, len(imgs), figsize=(4.2 * len(imgs), 4))
    for a, im, t in zip(np.atleast_1d(ax), imgs, titles):
        v = im.array
        a.imshow(v.T, origin="lower", cmap="gray", norm=PowerNorm(0.5, vmin=v.min(), vmax=np.percentile(v, 99.9)))
        a.set_title(t); a.axis("off")
    plt.tight_layout(); return fig

window = 8.0 if QUICK else 12.0
haadf, maadf = simulate(atoms, fp=0 if QUICK else 8, window=window)
dose = 1e6
fig = show([haadf, noisy(haadf, dose), maadf, noisy(maadf, dose, 1)],
           ["HAADF clean", f"HAADF {dose:.0e} e/A$^2$", "MAADF clean", f"MAADF {dose:.0e} e/A$^2$"])
fig.savefig(f"{OUT}/sac_stem.png", dpi=120)"""),
md("""## 5. Labelled dataset for ML

Each sample is a noisy HAADF image with labels: the atom positions in pixels, the species, and the metal. Possible uses:
atom finding, N vs C classification, metal identification, and dose-robust denoising. On a GPU, ~100 samples take a few
minutes; on the CPU keep `n` small."""),
code("""METALS = ["Fe", "Co", "Ni", "Cu", "Pt"]

def make_sample(k, window=12.0, pixel=0.1):
    rng = np.random.default_rng(k)
    metal, n_N = rng.choice(METALS), int(rng.integers(0, 5))
    dose = float(10 ** rng.uniform(4, 6.5))
    a = sac_model(metal, n_N, size=window + 6, seed=k)
    h, _ = simulate(a, fp=0, window=window, pixel=pixel)
    img = noisy(h, dose, seed=k).array.astype(np.float32)
    origin = a.cell.diagonal()[:2] / 2 - window / 2
    xy = (a.positions[:, :2] - origin) / pixel
    keep = np.all((xy >= 0) & (xy < img.shape), axis=1)
    return dict(image=img, xy_px=xy[keep].astype(np.float32),
                species=np.array(a.get_chemical_symbols())[keep], metal=metal, n_N=n_N, dose=dose)

n = 2 if QUICK else 16
samples = [make_sample(k, window=6.0 if QUICK else 12.0) for k in range(n)]
np.savez_compressed(f"{OUT}/sac_dataset.npz",
                    images=np.stack([s["image"] for s in samples]),
                    metal=np.array([s["metal"] for s in samples]), n_N=np.array([s["n_N"] for s in samples]),
                    dose=np.array([s["dose"] for s in samples]),
                    xy_px=np.array([s["xy_px"] for s in samples], dtype=object),
                    species=np.array([s["species"] for s in samples], dtype=object))
fig, ax = plt.subplots(1, min(n, 4), figsize=(4 * min(n, 4), 4))
for a, s in zip(np.atleast_1d(ax), samples):
    a.imshow(s["image"].T, origin="lower", cmap="gray")
    m = s["species"] == "N"
    a.scatter(*s["xy_px"][m].T, s=60, facecolors="none", edgecolors="tab:blue")
    a.set_title(f"{s['metal']}-N{s['n_N']}, {s['dose']:.0e} e/A$^2$"); a.axis("off")
plt.tight_layout()
print(f"saved {n} samples to {OUT}/sac_dataset.npz")"""),
md("""## 6. Digital twins and resources

| Twin | Where | Runs in Colab? |
|---|---|---|
| DTMicroscope (UTK; STEM, AFM) | [Colab notebooks](https://github.com/pycroscopy/DTMicroscope/tree/main/notebooks), e.g. [atom finding](https://colab.research.google.com/github/pycroscopy/DTMicroscope/blob/main/notebooks/STEM/5_atom_finding_COLAB-Hackathon.ipynb) | yes |
| EDMORE (HU Berlin; TEM + SEM twins, MCP) | [desktop app](https://ben-mengz.github.io/EDMORE/) | no, local only (Colab cannot reach `localhost`) |
| TEM-view (Northwestern; MCP) | https://advanced-em.github.io/TEM-view/ | via its web API |
| Virtual SEM (INL) | https://virtual-sem-hackathon.bracara-photonics.com/ | via its web API |

**Workflow:** build on the twins locally and keep the heavy simulation and ML training here on a Colab GPU. Exchange data
through the shared Drive folder or the GitHub repo.

**Team rules:** commit notebooks *with* outputs cleared, record every parameter in the dataset, and only use open data.""")
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}})
nbf.write(nb, str(__import__("pathlib").Path(__file__).with_name("team_starter.ipynb")))
print("written")
