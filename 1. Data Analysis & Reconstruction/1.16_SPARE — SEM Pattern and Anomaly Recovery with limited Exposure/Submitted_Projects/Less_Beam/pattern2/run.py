"""python run.py --inputs <dir>/inputs.json --output prediction.zip   (Pattern 2, NumPy only)"""
import argparse
import json
from io import BytesIO
from math import erf
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

import defects
import pipeline

FILTERS = ((6, 3.5, 3.0), (8, 3.0, 2.0), (10, 2.5, 1.5))
DECLIP_SIGMA = 0.44
DEFECT_SMOOTH = (1.0, 1.5)      # lighter blur inside defect windows


def declip(img, sigma):
    """Invert x -> E[clip(x + N(0, sigma), 0, 1)]."""
    s = np.linspace(-1.5, 2.5, 4001)
    Phi = np.vectorize(lambda t: 0.5 * (1 + erf(t / np.sqrt(2))))
    a, b = -s / sigma, (1 - s) / sigma
    phi = lambda t: np.exp(-t * t / 2) / np.sqrt(2 * np.pi)
    mean = s * (Phi(b) - Phi(a)) + sigma * (phi(a) - phi(b)) + 1 - Phi(b)
    return np.clip(np.interp(img, mean, s), 0, 1)


def confirmed_defects(frames, recon):
    """Keep a dark break only if it shows in the raw mean and again in the denoised image."""
    raw = defects.detect(frames)
    old, defects.THR = defects.THR, 0.14
    seen = defects.detect(recon[None])
    defects.THR = old
    return [p for p in raw if any(np.hypot(p[0] - q[0], p[1] - q[1]) <= 8 for q in seen)]


def along_lines(img, points, sx=30, tau=0.007):
    """Average along the lines, only where that agrees with the denoised image; defects are left alone."""
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    keep = np.ones(img.shape)
    for x, y in points:
        keep[(np.abs(xx - x) < 18) & (np.abs(yy - y) < 24)] = 0
    long = pipeline.smooth(img * keep, 0, sx) / np.maximum(pipeline.smooth(keep, 0, sx), 1e-3)
    diff = pipeline.smooth((pipeline.smooth(img, 1, 3) - long) ** 2, 2, 4)
    w = pipeline.smooth(np.exp(-(diff / tau) ** 2) * keep, 1, 1)
    return w * long + (1 - w) * img


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    manifest = json.loads(a.inputs.read_text())
    used = {s: v for s, v in manifest["frame_ids"].items() if len(v)}
    found, images = {}, {}
    for field in manifest["cases"]:
        frames = []
        for setting in used:
            st = np.load(a.inputs.parent / "frames" / setting / f"{field}.npy", allow_pickle=False)
            frames.extend(st[None] if st.ndim == 2 else st)
        mean = np.mean(np.asarray(frames, np.float64), axis=0)
        # two patch filters with different patch heights; their errors partly cancel
        recon = sum(pipeline.denoise(mean, ph=ph, pw=32, group=64, step=4, thr=thr, mu=mu, guide_sigma=(1.2, 8))
                    for ph, thr, mu in FILTERS) / len(FILTERS)
        sharp = declip(pipeline.smooth(recon, *DEFECT_SMOOTH), DECLIP_SIGMA)
        recon = declip(pipeline.smooth(recon, 1.0, 2.2), DECLIP_SIGMA)
        points = confirmed_defects(np.asarray(frames, np.float64), recon)
        found[field] = [p for p in points if p[1] < mean.shape[0] - 8]   # drop bottom-edge artefacts
        recon = along_lines(recon, found[field])
        yy, xx = np.mgrid[:recon.shape[0], :recon.shape[1]]
        inside = np.zeros(recon.shape)
        for x, y in found[field]:
            inside[(np.abs(xx - x) < 14) & (np.abs(yy - y) < 22)] = 1
        inside = pipeline.smooth(inside, 3, 3)
        recon = inside * sharp + (1 - inside) * recon
        images[field] = np.clip(recon, 0, 1).astype(np.float32)
    with ZipFile(a.output, "w", ZIP_DEFLATED) as z:
        z.writestr("submission.json", json.dumps(
            {"frames_by_setting": {s: len(v) for s, v in used.items()}, "defects": found}))
        for field, im in images.items():
            buf = BytesIO()
            np.save(buf, im, allow_pickle=False)
            z.writestr(f"images/{field}.npy", buf.getvalue())


if __name__ == "__main__":
    main()
