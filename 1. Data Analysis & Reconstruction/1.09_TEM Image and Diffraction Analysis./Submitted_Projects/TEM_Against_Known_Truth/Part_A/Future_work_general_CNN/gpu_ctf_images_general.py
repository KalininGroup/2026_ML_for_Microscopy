"""GPU generation of TEM-view CTF images for ANY microscope: accelerating voltage, Cs, pixel size, focal spread,
illumination convergence, defocus (under- and overfocus), two-fold astigmatism, and many specimen areas.

How this differs from gpu_ctf_images.py (which reproduces only the challenge microscope: 200 kV, Cs 1.2 mm, 0.893 Å/px,
one 20 nm area of gold on carbon):

    gpu_ctf_images.py          exports the EXIT WAVE ψ0 at 200 kV. ψ0 depends on the voltage, so that file is 200 kV only.
    this file                  exports TEM-view's raw PROJECTED-POTENTIAL map instead (it does not depend on the optics)
                               for many specimen areas and fields of view, and redoes every optics-dependent step on the GPU:

    raw map (TEM-view physics.projectMaps, one per specimen area and pixel size)
      -> transmission at voltage kV        (physics.js transmission: phase ∝ σ(kV), soft-clipped, plus absorption)
      -> Fourier transform
      -> × temporal envelope (focal spread Δ) × spatial envelope (convergence α) × exp(−iχ)
            χ = πλk²[Δf + A1 cos2(φ − φA)] + ½πCsλ³k⁴
      -> inverse Fourier transform -> intensity -> central 224 × 224 crop

Every image in a batch can have its own map, voltage, Cs, envelope and aberrations. At 200 kV, Cs 1.2 mm on the
challenge's area it gives the same images as gpu_ctf_images.py (checked by `verify`).

Usage:
    python gpu_ctf_images_general.py export      # once, on the Mac (Node.js + TEM-view): writes specimen_maps_general.npz
    python gpu_ctf_images_general.py verify      # compare with gpu_ctf_images.py and with TEM-view at 80 and 300 kV (Mac)
    python gpu_ctf_images_general.py benchmark   # images per second (HPC or Mac)
    python gpu_ctf_images_general.py show        # save a PNG of example images and spectra for different microscopes

In Python:
    from gpu_ctf_images_general import GeneralCTFGenerator, Ranges
    gen = GeneralCTFGenerator("specimen_maps_general.npz", device="cuda")
    images, labels = gen.random_batch(256, Ranges(), split="train")   # labels: dict of 1D tensors (see LABELS)

Universal ("Scherzer") units. The ring pattern depends on the microscope only through two lengths:
    k_unit  = (Cs λ³)^(1/4)    k* = k · k_unit                (dimensionless spatial frequency)
    df_unit = √(Cs λ)          Δf* = Δf / df_unit, A1* = A1 / df_unit
and then χ = π k*² (Δf* + A1* cos 2(φ − φA)) + ½ π k*⁴, the same for every microscope. Defocus and astigmatism are
therefore drawn in these units so that every microscope gets the same variety of ring patterns.
At 200 kV, Cs 1.2 mm: df_unit = 54.9 nm, so the challenge's −150 to −20 nm is Δf* = −2.7 to −0.36.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)        # Part_A/, which holds ctf_tools.py
HPC = os.path.join(REPO, "HPC")     # the challenge model's code (used only for comparisons)
if HPC not in sys.path:
    sys.path.append(HPC)            # appended, so copies placed next to this file (e.g. on the HPC) come first
DEFAULT_MAPS = os.path.join(HERE, "specimen_maps_general.npz")
N_GRID, CROP = 256, 224          # TEM-view's TEM image: a 256-px simulation grid, of which the central 224 px are shown
MC2 = 510998.95                  # electron rest energy, eV

# The labels random_batch returns, all per image
LABELS = ("defocus_nm", "astigmatism_nm", "astigmatism_deg", "kV", "Cs_mm", "pixel_A",
          "focal_spread_A", "convergence_mrad", "map")


# ======================================================================================== physics (as TEM-view physics.js)
def wavelength_A(kV):
    V = np.asarray(kV, np.float64) * 1e3
    return 12.2643 / np.sqrt(V * (1 + 0.978476e-6 * V))


def sigma(kV):
    """Interaction constant, rad / (V·Å) (physics.js sigmaOf)."""
    V = np.asarray(kV, np.float64) * 1e3
    return (2 * np.pi) / (wavelength_A(kV) * V) * (MC2 + V) / (2 * MC2 + V)


def focal_spread_A(kV, Cc_mm, dE_eV, dV_V=1e-6, dI_I=0.5e-6):
    """Focal spread Δ (Å) from Cc and the energy spread, as TEM-view profile.js focalSpread."""
    E = np.asarray(kV, np.float64) * 1e3
    sE = dE_eV / 2.355 / E
    rel = (1 + E / MC2) / (1 + E / (2 * MC2))
    return Cc_mm * 1e7 * rel * np.sqrt(sE ** 2 + dV_V ** 2 + 4 * dI_I ** 2)


def units(kV, Cs_mm):
    """(df_unit in nm, k_unit in Å): the lengths that make the ring pattern microscope-independent."""
    lam, Cs = wavelength_A(kV), np.asarray(Cs_mm, np.float64) * 1e7
    return np.sqrt(Cs * lam) / 10, (Cs * lam ** 3) ** 0.25


# ======================================================================================== 1. export (Node.js, once)
# Starts TEM-view as gpu_ctf_images.py does (the hackathon kit's way), sets TEM mode with the corrector off, and for
# each requested specimen area writes the raw projected-potential map that Sim.maps gives the image simulation.
EXPORT_JS = r"""
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
const root = process.env.TEMVIEW_ROOT, out = process.argv[2], areas = JSON.parse(process.argv[3]);
const mod = (f) => import(pathToFileURL(join(root, 'js', f)).href);
const [{ Sim }, { defaultState }, ops, { ScriptCore }, { describe }, P] = await Promise.all(
  [mod('sim.js'), mod('state.js'), mod('ops.js'), mod('scripting.js'), mod('voice.js'), mod('physics.js')]);
const S = defaultState();
S.mode = 'tem'; S.spec = 'au';
const sim = new Sim(S);
ops.specState(S, sim, 'au');
S.df = S.dfFam.tem;
const run = (op) => { ops.runOpState(S, sim, op); return op.op === 'analyze' ? (op.result ?? { error: op.error }) : describe(op); };
const api = { S, sim, setSpec: (v) => ops.specState(S, sim, v), setMode: (m) => ops.modeState(S, sim, m) };
const core = new ScriptCore({ name: 'gpu-export-general', S, sim, run, busy: () => null, scenarioApi: api });
const meta = [];
areas.forEach((a, i) => {
  core.call('set', { mode: 'tem', specimen: a.specimen, kV: 200, corrector: false, fov_nm: a.fov_nm });
  sim.restoreSpecimen(); sim.freshArea();
  core.call('acquire', {});                                  // as gpu_ctf_images.py, so the challenge area matches it
  if (a.dx_nm || a.dy_nm) { core.call('move', { dx_nm: a.dx_nm || 0, dy_nm: a.dy_nm || 0 }); sim.freshArea(); }
  const dx = sim.fovA() / 224;
  const maps = sim.maps({ n: 256, dx });
  writeFileSync(join(out, `map_${i}.f32`), Buffer.from(Float32Array.from(maps.phase).buffer));
  meta.push({ ...a, dx_A: dx, cx: S.cx, cy: S.cy, magCal: S.profile.magCal, thick_nm: S.thick,
              name: sim.spec.name, beam_sensitive: !!sim.spec.beamSensitive });
});
writeFileSync(join(out, 'meta.json'), JSON.stringify(meta));
"""

# The specimen areas exported by default. Gold particles sit within about ±20 nm of the stage centre on a carbon film,
# so moving the stage gives new particle arrangements, and far moves give carbon film only (the classic CTF case).
# Fields of view 12–40 nm give pixel sizes 0.54–1.79 Å. Three separate groups of areas:
#   train   used to make training images
#   val     held out of training; used to pick the best model, for early stopping and by Optuna
#   test    used by nothing but the final 1000-image test set, so its score is an honest one. It includes a pixel size
#           never trained on (fov 35 nm, 1.56 Å; tag "unseen_pixel") and a specimen never trained on (MAPbBr₃ nanocubes;
#           tag "unseen_specimen").
FOVS = (12, 16, 20, 25, 30, 40)
MOVES = ((0, 0), (12, 9), (-14, 11), (10, -15), (-9, -12), (45, 0), (0, -50))   # nm
VAL_MOVES = {(-9, -12), (0, -50)}
TEST_MOVES = ((-3, 16), (16, 2), (-40, 25))                                        # two near the gold, one carbon only


def default_areas():
    areas = []
    for fov in FOVS:
        for dx, dy in MOVES:
            areas.append(dict(specimen="au", fov_nm=fov, dx_nm=dx, dy_nm=dy, split="val" if (dx, dy) in VAL_MOVES else "train"))
        for dx, dy in TEST_MOVES:
            areas.append(dict(specimen="au", fov_nm=fov, dx_nm=dx, dy_nm=dy, split="test"))
    # other specimens with amorphous material in them, for variety in what the rings sit on
    for spec, fovs, test_fov in (("cspb", (12, 20, 30), 25), ("si", (12, 20, 30), 16), ("bio", (20, 40), 30)):
        for k, fov in enumerate(fovs):
            areas.append(dict(specimen=spec, fov_nm=fov, dx_nm=0, dy_nm=0, split="val" if k == 1 else "train"))
        areas.append(dict(specimen=spec, fov_nm=test_fov, dx_nm=0, dy_nm=0, split="test"))
    # generalisation checks, test only
    for dx, dy in ((0, 0), (14, -6), (-40, 25)):
        areas.append(dict(specimen="au", fov_nm=35, dx_nm=dx, dy_nm=dy, split="test", tag="unseen_pixel"))
    for fov in (16, 25):
        areas.append(dict(specimen="mapb", fov_nm=fov, dx_nm=0, dy_nm=0, split="test", tag="unseen_specimen"))
    return areas


def find_up(*names):
    """The first folder called `name` beside this folder or beside any folder above it (TEM-view and the hackathon
    kit are cloned next to the repo, which is two levels up from here in the repo but may be one level up on the HPC)."""
    d = HERE
    for _ in range(5):
        d = os.path.dirname(d)
        p = os.path.join(d, *names)
        if os.path.exists(p):
            return p
    return None


def find_temview():
    for path in (os.environ.get("TEMVIEW_ROOT"), find_up("TEM-view")):
        if path and os.path.exists(os.path.join(path, "js", "sim.js")):
            return os.path.abspath(path)
    raise FileNotFoundError("TEM-view not found: clone it next to this repo or set TEMVIEW_ROOT")


def export_maps(out_path=DEFAULT_MAPS, areas=None):
    """Run TEM-view (Node.js) once and save the raw maps for every area, plus their metadata, to an .npz file."""
    areas = areas or default_areas()
    node = shutil.which("node") or next((p for p in ("/opt/homebrew/bin/node", "/usr/local/bin/node") if os.path.exists(p)), None)
    if not node:
        raise FileNotFoundError("Node.js not found")
    with tempfile.TemporaryDirectory() as tmp:
        script = os.path.join(tmp, "export.mjs")
        open(script, "w").write(EXPORT_JS)
        subprocess.run([node, script, tmp, json.dumps(areas)], check=True, env=dict(os.environ, TEMVIEW_ROOT=find_temview()))
        meta = json.load(open(os.path.join(tmp, "meta.json")))
        maps = np.stack([np.fromfile(os.path.join(tmp, f"map_{i}.f32"), np.float32).reshape(N_GRID, N_GRID) for i in range(len(meta))])
    commit_file = find_up("TEM-view-hackathon-2026", "TEMVIEW_COMMIT") or ""
    info = {"temview_commit": open(commit_file).read().strip() if os.path.exists(commit_file) else "unknown", "areas": meta}
    np.savez_compressed(out_path, maps=maps, info=json.dumps(info))
    print(f"saved {len(meta)} maps to {os.path.basename(out_path)} ({os.path.getsize(out_path) / 1e6:.1f} MB)")
    for m in meta:
        print(f"  {m['specimen']:5s} fov {m['fov_nm']:2d} nm  pixel {m['dx_A']:.3f} Å  moved ({m['dx_nm']:4d}, {m['dy_nm']:4d}) nm  {m['split']} {m.get('tag', '')}")
    return out_path


# ======================================================================================== 2. the GPU image generator
@dataclass
class Ranges:
    """What random_batch draws. Defocus and astigmatism are in universal units (see the top of this file)."""
    kV: tuple = (60.0, 300.0)               # uniform
    Cs_mm: tuple = (0.5, 3.0)               # log-uniform; uncorrected microscopes (corrected ones need their own model)
    defocus_star: tuple = (-5.5, 1.5)       # Δf* (−5.5 ≈ −300 nm at 200 kV/1.2 mm; +1.5 ≈ +80 nm)
    overfocus_fraction: float = 0.15        # share of images with Δf* > 0 (the rest are underfocus)
    astig_star_max: float = 1.5             # A1* (≈ 80 nm at 200 kV/1.2 mm)
    small_astig_fraction: float = 0.3       # share with A1* < astig_star_small (well-corrected microscopes are common)
    astig_star_small: float = 0.15
    Cc_mm: tuple = (1.0, 3.0)               # chromatic aberration -> focal spread
    dE_eV: tuple = (0.3, 1.2)               # energy spread (FWHM): cold FEG ≈ 0.3, Schottky ≈ 0.7, LaB6 ≈ 1–1.5
    convergence_mrad: tuple = (0.02, 0.3)   # log-uniform illumination semi-angle

    @staticmethod
    def challenge():
        """The hackathon microscope only (for a like-for-like check against the challenge model)."""
        df_u, _ = units(200.0, 1.2)
        return Ranges(kV=(200.0, 200.0), Cs_mm=(1.2, 1.2), defocus_star=(-150 / df_u, -20 / df_u), overfocus_fraction=0.0,
                      astig_star_max=40 / df_u, small_astig_fraction=0.0, Cc_mm=(1.2, 1.2), dE_eV=(0.7, 0.7),
                      convergence_mrad=(0.08, 0.08))


class GeneralCTFGenerator:
    """Noise-free TEM-view images for any microscope and aberrations, computed in batches on a GPU."""

    def __init__(self, path=DEFAULT_MAPS, device=None, double=False):
        z = np.load(path, allow_pickle=False)
        self.info = json.loads(str(z["info"]))
        self.areas = self.info["areas"]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.real = torch.float64 if double else torch.float32
        self.cplx = torch.complex128 if double else torch.complex64
        to = lambda a, dt=self.real: torch.tensor(np.asarray(a), dtype=dt, device=self.device)
        self.maps = to(z["maps"])                                             # (M, 256, 256) raw projected potential
        self.map_mean = self.maps.mean((-2, -1))
        self.dx = to([a["dx_A"] for a in self.areas])
        self.split = {s: torch.tensor([i for i, a in enumerate(self.areas) if a["split"] == s], device=self.device)
                      for s in ("train", "val", "test")}
        f = np.fft.fftfreq(N_GRID)                                            # cycles per pixel; divide by dx for Å⁻¹
        fx, fy = np.meshgrid(f, f)
        self.f2 = to(fx ** 2 + fy ** 2)
        self.phi = to(np.arctan2(fy, fx))
        self.o = (N_GRID - CROP) // 2

    def find_map(self, specimen="au", fov_nm=20, dx_nm=0, dy_nm=0):
        for i, a in enumerate(self.areas):
            if (a["specimen"], a["fov_nm"], a["dx_nm"], a["dy_nm"]) == (specimen, fov_nm, dx_nm, dy_nm):
                return i
        raise KeyError((specimen, fov_nm, dx_nm, dy_nm))

    def images(self, map_idx, kV, Cs_mm, defocus_nm, astigmatism_nm, astigmatism_deg, focal_spread_A, convergence_mrad, chunk=64):
        """Noise-free images (B, 224, 224). Every argument is a 1D tensor/array of length B (or a scalar).
        Negative defocus = underfocus."""
        B = max(v.numel() if torch.is_tensor(v) else np.size(v) for v in (map_idx, kV, Cs_mm, defocus_nm, astigmatism_nm, astigmatism_deg, focal_spread_A, convergence_mrad))
        col = lambda v: torch.as_tensor(v, dtype=self.real, device=self.device).reshape(-1, 1, 1).expand(B, 1, 1)
        idx = torch.as_tensor(map_idx, device=self.device).long().reshape(-1).expand(B)
        V = col(kV) * 1e3
        lam = 12.2643 / torch.sqrt(V * (1 + 0.978476e-6 * V))
        sig = (2 * np.pi) / (lam * V) * (MC2 + V) / (2 * MC2 + V)
        c = 0.0032 * sig / float(sigma(200.0))                                # transmission strength (physics.js)
        Cs, df, a1 = col(Cs_mm) * 1e7, col(defocus_nm) * 10, col(astigmatism_nm) * 10
        ang, D, conv = torch.deg2rad(col(astigmatism_deg)), col(focal_spread_A), col(convergence_mrad) * 1e-3
        out = []
        for s in range(0, B, chunk):
            sl = slice(s, s + chunk)
            m = idx[sl]
            # transmission function (physics.js transmission): soft-clipped phase and a weak absorption
            raw = (self.maps[m] - self.map_mean[m][:, None, None]) * c[sl]
            S = 1.25
            psi0 = torch.polar(torch.exp(-0.04 * raw.clamp(min=0)), S * torch.tanh(raw / S))
            dx = self.dx[m][:, None, None]
            k2 = self.f2 / dx ** 2
            k = torch.sqrt(k2)
            l, cs = lam[sl], Cs[sl]
            chi = np.pi * l * k2 * (df[sl] + a1[sl] * torch.cos(2 * (self.phi - ang[sl]))) + 0.5 * np.pi * cs * l ** 3 * k2 ** 2
            Et = torch.exp(-0.5 * np.pi ** 2 * l ** 2 * D[sl] ** 2 * k2 ** 2)
            g = df[sl] * l * k + cs * l ** 3 * k * k2                         # mean defocus only, as TEM-view
            H = Et * torch.exp(-(np.pi * conv[sl] / l) ** 2 * g ** 2)
            psi = torch.fft.ifft2(torch.fft.fft2(psi0) * torch.polar(H, -chi))
            I = psi.real ** 2 + psi.imag ** 2
            out.append(I[:, self.o:self.o + CROP, self.o:self.o + CROP].float())
        return torch.cat(out)

    def random_labels(self, batch, r=Ranges(), split="train", generator=None, maps=None):
        """Random microscopes and aberrations. Returns a dict of 1D tensors (keys: LABELS, plus the universal values)."""
        dev, g = self.device, generator
        u = lambda lo, hi: lo + (hi - lo) * torch.rand(batch, device=dev, dtype=self.real, generator=g)
        logu = lambda lo, hi: torch.exp(u(np.log(lo), np.log(hi)))
        pool = self.split[split] if maps is None else torch.as_tensor(maps, device=dev)
        lab = {"map": pool[torch.randint(len(pool), (batch,), device=dev, generator=g)]}
        lab["kV"] = u(*r.kV)
        lab["Cs_mm"] = logu(*r.Cs_mm)
        lo, hi = r.defocus_star
        over = torch.rand(batch, device=dev, generator=g) < r.overfocus_fraction
        dfs = torch.where(over, u(0.0, max(hi, 0.0)), u(lo, min(hi, 0.0)))
        small = torch.rand(batch, device=dev, generator=g) < r.small_astig_fraction
        a1s = torch.where(small, u(0.0, r.astig_star_small), u(0.0, r.astig_star_max))
        V = lab["kV"] * 1e3
        lam = 12.2643 / torch.sqrt(V * (1 + 0.978476e-6 * V))
        df_unit = torch.sqrt(lab["Cs_mm"] * 1e7 * lam) / 10                    # nm
        lab["defocus_star"], lab["astig_star"] = dfs, a1s
        lab["defocus_nm"], lab["astigmatism_nm"] = dfs * df_unit, a1s * df_unit
        lab["astigmatism_deg"] = u(0.0, 180.0)
        Cc, dE = u(*r.Cc_mm), u(*r.dE_eV)
        E = V
        rel = (1 + E / MC2) / (1 + E / (2 * MC2))
        lab["focal_spread_A"] = Cc * 1e7 * rel * torch.sqrt((dE / 2.355 / E) ** 2 + 1e-12 + 4 * 0.25e-12)
        lab["convergence_mrad"] = logu(*r.convergence_mrad)
        lab["pixel_A"] = self.dx[lab["map"]]
        lab["df_unit_nm"] = df_unit
        lab["k_unit_A"] = (lab["Cs_mm"] * 1e7 * lam ** 3) ** 0.25
        return lab

    def random_batch(self, batch, r=Ranges(), split="train", generator=None, maps=None):
        lab = self.random_labels(batch, r, split, generator, maps)
        img = self.images(lab["map"], lab["kV"], lab["Cs_mm"], lab["defocus_nm"], lab["astigmatism_nm"], lab["astigmatism_deg"],
                          lab["focal_spread_A"], lab["convergence_mrad"])
        return img, lab


# ======================================================================================== 3. checks
def verify(path=DEFAULT_MAPS, n_cases=12, seed=0):
    """(1) At the challenge microscope on the challenge area, compare with gpu_ctf_images.py (itself checked against
    TEM-view). (2) At 80 and 300 kV and other fields of view, compare with TEM-view's own images through the kit."""
    rng = np.random.default_rng(seed)
    gen = GeneralCTFGenerator(path, device="cpu", double=True)
    ok = True

    old_path = next((p for p in (os.path.join(HERE, "exit_wave_au_20nm.npz"), os.path.join(HPC, "exit_wave_au_20nm.npz"))
                     if os.path.exists(p)), os.path.join(HERE, "exit_wave_au_20nm.npz"))
    if os.path.exists(old_path):
        from gpu_ctf_images import CTFImageGenerator
        old = CTFImageGenerator(old_path, device="cpu", double=True)
        p = old.params
        i = gen.find_map("au", 20, 0, 0)
        df, a1, ang = rng.uniform(-150, -5, n_cases), rng.uniform(0, 50, n_cases), rng.uniform(0, 180, n_cases)
        ref = old.images(df, a1, ang).numpy()
        img = gen.images(i, 200.0, p["Cs_A"] / 1e7, df, a1, ang, p["focal_spread_A"], p["convergence_rad"] * 1e3).numpy()
        err = np.abs(img - ref).max()
        print(f"200 kV, challenge area, vs gpu_ctf_images.py: largest pixel difference {err:.1e}")
        ok &= err < 1e-6
    else:
        print("exit_wave_au_20nm.npz not found: skipping the comparison with gpu_ctf_images.py")

    try:
        sys.path.insert(0, REPO)
        import ctf_tools as ct
        tem = ct.connect()
    except Exception as e:                                           # noqa: BLE001
        print(f"TEM-view kit not available ({e}): skipping the 80/300 kV comparison")
        return ok
    for kV, fov in ((80, 20), (300, 20), (300, 12), (80, 40)):
        tem.set(mode="tem", specimen="au", kV=kV, corrector=False, fov_nm=fov)
        tem.fresh_specimen()
        st0 = tem.state()
        i = gen.find_map("au", fov, 0, 0)
        worst = 0.0
        for _ in range(3):
            df, a1, ang = float(rng.uniform(-150, -5)), float(rng.uniform(0, 50)), float(rng.uniform(0, 180))
            tem.set(defocus_nm=df); tem.aberrations(A1=(a1, ang))
            ref = tem.acquire().arrays["image"].astype(np.float64)
            st = tem.state()
            D = focal_spread_A(kV, 1.2, 0.7)                           # TEM-view's generic200 profile: Cc 1.2 mm, dE 0.7 eV
            img = gen.images(i, kV, 1.2, st["defocus_nm"], st["aberrations"]["A1"], st["aberrations"]["A1a"], D, 0.08).numpy()[0]
            worst = max(worst, np.abs(img - ref).max())
        print(f"{kV} kV, fov {fov} nm (pixel {gen.dx[i]:.3f} Å) vs TEM-view: largest pixel difference {worst:.1e}")
        ok &= worst < 1e-4
    print("MATCHES" if ok else "DOES NOT MATCH: do not use for training")
    return ok


def benchmark(path=DEFAULT_MAPS, batch=256, repeats=10, device=None):
    gen = GeneralCTFGenerator(path, device=device)
    sync = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(gen.device.type, lambda: None)
    gen.random_batch(batch); sync()
    t = time.time()
    for _ in range(repeats):
        gen.random_batch(batch)
    sync()
    rate = batch * repeats / (time.time() - t)
    print(f"{gen.device}: {rate:,.0f} images per second (batch {batch})")
    return rate


def show(path=DEFAULT_MAPS, out=None, seed=1):
    """Example images and power spectra for a range of microscopes (PNG)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gen = GeneralCTFGenerator(path, device="cpu")
    scopes = [(80, 1.0, -60), (200, 1.2, -80), (300, 2.7, -120), (300, 0.5, 30)]   # kV, Cs, defocus nm
    fig, ax = plt.subplots(2, len(scopes), figsize=(3.2 * len(scopes), 6.6), layout="constrained")
    for j, (kV, Cs, df) in enumerate(scopes):
        i = gen.find_map("au", 20, 45, 0)
        img = gen.images(i, kV, Cs, df, 8.0, 30.0, focal_spread_A(kV, 1.2, 0.7), 0.08)[0]
        g = torch.Generator().manual_seed(seed)
        noisy = torch.poisson(img / img.mean() * 500, generator=g)
        ps = torch.fft.fftshift(torch.fft.fft2(noisy - noisy.mean()).abs() ** 2).log()
        ax[0, j].imshow(noisy, cmap="gray"); ax[1, j].imshow(ps, cmap="magma", vmin=float(ps.quantile(0.3)), vmax=float(ps.quantile(0.999)))
        du, _ = units(kV, Cs)
        ax[0, j].set_title(f"{kV} kV, Cs {Cs} mm\ndefocus {df:+} nm (Δf* {df / du:+.2f})", fontsize=9)
        for a in ax[:, j]:
            a.set_xticks([]); a.set_yticks([])
    ax[0, 0].set_ylabel("image (500 e⁻/px)"); ax[1, 0].set_ylabel("power spectrum")
    out = out or os.path.join(HERE, "general_examples.png")
    fig.savefig(out, dpi=110)
    print(f"saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["export", "verify", "benchmark", "show"])
    ap.add_argument("--maps", default=DEFAULT_MAPS, help="path of the exported .npz")
    ap.add_argument("--batch", type=int, default=256, help="benchmark: images per batch")
    ap.add_argument("--device", default=None, help="benchmark: cuda, mps or cpu (default: cuda if available)")
    ap.add_argument("--out", default=None, help="show: PNG path")
    a = ap.parse_args()
    if a.command == "export":
        export_maps(a.maps)
    elif a.command == "verify":
        sys.exit(0 if verify(a.maps) else 1)
    elif a.command == "benchmark":
        benchmark(a.maps, a.batch, device=a.device)
    else:
        show(a.maps, a.out)
