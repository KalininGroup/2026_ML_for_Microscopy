"""GPU generation of TEM-view's CTF images, from the specimen's exit wave.

TEM-view forms a TEM image like this (TEM-view js/sim.js, Sim.lensWave and Sim.computeTEM):

    exit wave ψ0  (the specimen's transmission function, 256 × 256 px; it does not depend on the optics)
      -> Fourier transform
      -> × objective aperture × temporal envelope Et(k) × spatial envelope Es(k) × exp(−iχ(k))
      -> inverse Fourier transform -> intensity |ψ|²
      -> (motion blur if the holder drifts by ≥ 0.3 px during the 1 s exposure)
      -> central 224 × 224 crop

Only χ and Es depend on defocus and astigmatism. So we export ψ0 from TEM-view once and then compute images for any
optics on a GPU, thousands per second, instead of 25 per second through the simulator. Training can then draw
brand-new optics for every batch.

Usage (run from Part_A/ or from HPC/):

    python HPC/gpu_ctf_images.py export      # once, on a machine with Node.js and TEM-view (the Mac):
                                             #   writes HPC/exit_wave_au_20nm.npz (about 1 MB)
    python HPC/gpu_ctf_images.py verify      # compare with TEM-view's own images (Mac; needs the simulator)
    python HPC/gpu_ctf_images.py benchmark   # images per second on this machine (HPC or Mac)

In Python (on the HPC only this file, the .npz and PyTorch are needed):

    from gpu_ctf_images import CTFImageGenerator
    gen = CTFImageGenerator("exit_wave_au_20nm.npz", device="cuda")
    images = gen.images(defocus_nm, astigmatism_nm, astigmatism_deg)        # 1D tensors of length B -> (B, 224, 224)
    images, labels = gen.random_batch(256)                                  # random optics in the training ranges

The images are NOISE-FREE, exactly like TEM-view's (mean ≈ 0.98). Add Poisson noise as the challenge does:
scale each image to a mean of counts_per_px and draw torch.poisson.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)        # Part_A/, which holds ctf_tools.py
DEFAULT_EXIT_WAVE = os.path.join(HERE, "exit_wave_au_20nm.npz")

# The microscope as in the challenge: TEM mode, gold on carbon, 200 kV, corrector off (Cs = 1.2 mm), 20 nm field of view.
MICROSCOPE = {"mode": "tem", "specimen": "au", "kV": 200, "corrector": False, "fov_nm": 20}


# ======================================================================================== 1. export (Node.js, once)
# A small Node.js script that starts TEM-view the same way as the hackathon kit's driver
# (TEM-view-hackathon-2026/kit/temview_kit/driver.mjs), sets the challenge's microscope, and writes out the exit wave
# and every parameter of the image formation.
EXPORT_JS = r"""
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
const root = process.env.TEMVIEW_ROOT, out = process.argv[2], settings = JSON.parse(process.argv[3]);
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
const core = new ScriptCore({ name: 'gpu-export', S, sim, run, busy: () => null, scenarioApi: api });
core.call('set', settings);
sim.restoreSpecimen(); sim.freshArea();
core.call('acquire', {});                       // advance the simulation exactly as an acquisition does
const n = 256, c = 224, dx = sim.fovA() / c;
const maps = sim.maps({ n, dx });
const ex = P.transmission(maps.phase, S.kV);    // the exit wave, as Sim.lensWave computes it
writeFileSync(join(out, 'exit_re.f64'), Buffer.from(Float64Array.from(ex.re).buffer));
writeFileSync(join(out, 'exit_im.f64'), Buffer.from(Float64Array.from(ex.im).buffer));
const frac = S.camera === 'ded' ? 0.1 : 1, tExp = sim.movie?.rec ? sim.movie.plan.dt : 1;
const params = {
  n, crop: c, dx_A: dx, kV: S.kV, wavelength_A: sim.lam, Cs_A: sim.CsA(),
  focal_spread_A: sim.focalSpread(), convergence_rad: sim.convTEM(),
  objective_aperture: S.objAp, residual_aberrations_A: sim.abA(), hidden_misalignment: S.mis ?? null,
  beam_tilt: sim.biasBeta(), drift_px: (sim.driftSpeed() * tExp * frac) / dx, drift_dir: sim.driftDir(),
  liquid: !!(sim.liquidNow?.()), camera: S.camera, holder: S.holder, profile: S.profile, settings,
};
writeFileSync(join(out, 'params.json'), JSON.stringify(params));
"""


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


def export_exit_wave(out_path=DEFAULT_EXIT_WAVE):
    """Run TEM-view (Node.js) once and save the exit wave plus image-formation parameters to an .npz file."""
    node = shutil.which("node") or next((p for p in ("/opt/homebrew/bin/node", "/usr/local/bin/node") if os.path.exists(p)), None)
    if not node:
        raise FileNotFoundError("Node.js not found")
    with tempfile.TemporaryDirectory() as tmp:
        script = os.path.join(tmp, "export.mjs")
        open(script, "w").write(EXPORT_JS)
        subprocess.run([node, script, tmp, json.dumps(MICROSCOPE)], check=True, env=dict(os.environ, TEMVIEW_ROOT=find_temview()))
        params = json.load(open(os.path.join(tmp, "params.json")))
        n = params["n"]
        re = np.fromfile(os.path.join(tmp, "exit_re.f64")).reshape(n, n)
        im = np.fromfile(os.path.join(tmp, "exit_im.f64")).reshape(n, n)
    commit_file = find_up("TEM-view-hackathon-2026", "TEMVIEW_COMMIT")
    params["temview_commit"] = open(commit_file).read().strip() if commit_file else "unknown"
    np.savez(out_path, exit_wave=(re + 1j * im).astype(np.complex128), params=json.dumps(params))
    print(f"saved {out_path}")
    for k in ("dx_A", "wavelength_A", "Cs_A", "focal_spread_A", "convergence_rad", "objective_aperture", "drift_px",
              "beam_tilt", "hidden_misalignment", "residual_aberrations_A", "liquid"):
        print(f"  {k}: {params[k]}")
    return out_path


# ======================================================================================== 2. the GPU image generator
class CTFImageGenerator:
    """Noise-free TEM-view images for any defocus and two-fold astigmatism, computed in batches on a GPU."""

    def __init__(self, path=DEFAULT_EXIT_WAVE, device=None, double=False):
        z = np.load(path, allow_pickle=False)
        p = json.loads(str(z["params"]))
        self.params = p
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.real = torch.float64 if double else torch.float32
        cplx = torch.complex128 if double else torch.complex64
        n, dx, lam = p["n"], p["dx_A"], p["wavelength_A"]
        self.n, self.crop, self.lam, self.Cs = n, p["crop"], lam, p["Cs_A"]

        # the optics this file assumes are all off (they are for the challenge microscope); refuse silently wrong images
        if p["objective_aperture"] != "none":
            raise NotImplementedError(f"objective aperture {p['objective_aperture']!r} is not implemented")
        if any(p["residual_aberrations_A"][k] for k in ("A1", "B2", "A2", "A3")) or p["hidden_misalignment"]:
            raise NotImplementedError("residual aberrations or a hidden misalignment are set in the exported state")
        if any(p["beam_tilt"]) or p["liquid"]:
            raise NotImplementedError("beam tilt or a liquid cell is set in the exported state")
        if p["drift_px"] >= 0.3:
            raise NotImplementedError(f"motion blur ({p['drift_px']:.2f} px) is not implemented")

        to = lambda a, dt: torch.tensor(a, dtype=dt, device=self.device)
        self.exit_ft = torch.fft.fft2(to(z["exit_wave"], cplx))                  # Fourier transform of the exit wave, once
        f = np.fft.fftfreq(n, d=dx)                                              # = TEM-view's P.freq
        kx, ky = np.meshgrid(f, f)
        k2 = kx ** 2 + ky ** 2
        self.k = to(np.sqrt(k2), self.real)
        self.k2 = to(k2, self.real)
        self.phi = to(np.arctan2(ky, kx), self.real)
        D = p["focal_spread_A"]
        self.Et = to(np.exp(-0.5 * np.pi ** 2 * lam ** 2 * D ** 2 * k2 ** 2), self.real)   # temporal envelope
        self.es_scale = (np.pi * p["convergence_rad"] / lam) ** 2                          # spatial envelope prefactor
        self.o = (n - self.crop) // 2

    def images(self, defocus_nm, astigmatism_nm, astigmatism_deg, chunk=128):
        """Noise-free images, (B, 224, 224), for 1D tensors (or arrays) of length B. Negative defocus = underfocus."""
        as_t = lambda v: torch.as_tensor(v, dtype=self.real, device=self.device).reshape(-1, 1, 1)
        df, a1, ang = as_t(defocus_nm) * 10, as_t(astigmatism_nm) * 10, torch.deg2rad(as_t(astigmatism_deg))
        out = []
        for s in range(0, df.shape[0], chunk):
            d, a, t = df[s:s + chunk], a1[s:s + chunk], ang[s:s + chunk]
            # χ = (2π/λ)[½θ²(C1 + A1 cos2(φ−φ11)) + ¼θ⁴C3] with θ = λk   (physics.js chiFull)
            chi = np.pi * self.lam * self.k2 * (d + a * torch.cos(2 * (self.phi - t))) + 0.5 * np.pi * self.Cs * self.lam ** 3 * self.k2 ** 2
            g = d * self.lam * self.k + self.Cs * self.lam ** 3 * self.k * self.k2                 # uses the mean defocus only, as TEM-view
            H = self.Et * torch.exp(-self.es_scale * g ** 2)
            psi = torch.fft.ifft2(self.exit_ft * torch.polar(H, -chi))                             # ψ0 · H · exp(−iχ)
            I = psi.real ** 2 + psi.imag ** 2
            out.append(I[:, self.o:self.o + self.crop, self.o:self.o + self.crop].float())
        return torch.cat(out)

    def random_batch(self, batch, defocus_nm=(-150.0, -5.0), astigmatism_nm=(0.0, 50.0), generator=None):
        """Random optics, uniform in the given ranges (axis uniform in 0–180°), and their noise-free images.
        Returns (images (B, 224, 224), labels (B, 3) = defocus_nm, astigmatism_nm, astigmatism_deg)."""
        u = lambda lo, hi: lo + (hi - lo) * torch.rand(batch, device=self.device, dtype=self.real, generator=generator)
        labels = torch.stack([u(*defocus_nm), u(*astigmatism_nm), u(0.0, 180.0)], 1)
        return self.images(labels[:, 0], labels[:, 1], labels[:, 2]), labels.float()


# ======================================================================================== 3. checks
def verify(n_cases=40, path=DEFAULT_EXIT_WAVE, seed=0):
    """Compare GPU images with TEM-view's own (through the hackathon kit) for random optics, including the extremes."""
    sys.path.insert(0, REPO)
    import ctf_tools as ct
    tem = ct.connect()
    tem.set(**MICROSCOPE)
    tem.fresh_specimen()
    rng = np.random.default_rng(seed)
    optics = [(-150, 50, 10), (-5, 50, 170), (-5, 0, 0), (-150, 0, 0)] + \
             [(rng.uniform(-150, -5), rng.uniform(0, 50), rng.uniform(0, 180)) for _ in range(n_cases - 4)]
    truth, ref = [], []
    for df, a1, ang in optics:
        tem.set(defocus_nm=float(df)); tem.aberrations(A1=(float(a1), float(ang)))
        ref.append(tem.acquire().arrays["image"].astype(np.float64))
        st = tem.state()                                             # the values TEM-view actually used (defocus is rounded to 0.1 nm)
        truth.append((st["defocus_nm"], st["aberrations"]["A1"], st["aberrations"]["A1a"]))
    ref, truth = np.stack(ref), np.array(truth)
    devices = [("CPU, float64", "cpu", True)]
    if torch.cuda.is_available():
        devices.append(("CUDA GPU, float32", "cuda", False))
    elif torch.backends.mps.is_available():
        devices.append(("Apple GPU, float32", "mps", False))
    print(f"{len(optics)} cases, TEM-view image values {ref.min():.3f}–{ref.max():.3f} (mean {ref.mean():.3f})")
    ok = True
    for name, dev, double in devices:
        if dev == "mps":   # MPS has no float64 and limited complex support: compute there in float32 via CPU fallback if needed
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        gen = CTFImageGenerator(path, device=dev, double=double)
        img = gen.images(*truth.T).cpu().numpy().astype(np.float64)
        err = np.abs(img - ref)
        rel_rms = np.sqrt(((img - ref) ** 2).mean((1, 2)) / (ref ** 2).mean((1, 2)))
        print(f"{name:20s} largest pixel difference {err.max():.2e}, worst relative RMS difference {rel_rms.max():.2e}")
        ok &= err.max() < (1e-6 if double else 1e-3)
    print("MATCHES TEM-view" if ok else "DOES NOT MATCH TEM-view: do not use for training")
    return ok


def benchmark(path=DEFAULT_EXIT_WAVE, batch=256, repeats=10, device=None):
    gen = CTFImageGenerator(path, device=device)
    # GPUs queue work and run it later, so wait for it to finish before reading the clock
    sync = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(gen.device.type, lambda: None)
    gen.random_batch(batch); sync()
    t = time.time()
    for _ in range(repeats):
        gen.random_batch(batch)
    sync()
    rate = batch * repeats / (time.time() - t)
    print(f"{gen.device}: {rate:,.0f} images per second (batch {batch})")
    return rate


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["export", "verify", "benchmark"])
    ap.add_argument("--exit-wave", default=DEFAULT_EXIT_WAVE, help="path of the exported .npz")
    ap.add_argument("--cases", type=int, default=40, help="verify: number of optics to compare")
    ap.add_argument("--batch", type=int, default=256, help="benchmark: images per batch")
    ap.add_argument("--device", default=None, help="benchmark: cuda, mps or cpu (default: cuda if available)")
    a = ap.parse_args()
    if a.command == "export":
        export_exit_wave(a.exit_wave)
    elif a.command == "verify":
        sys.exit(0 if verify(a.cases, a.exit_wave) else 1)
    else:
        benchmark(a.exit_wave, a.batch, device=a.device)
