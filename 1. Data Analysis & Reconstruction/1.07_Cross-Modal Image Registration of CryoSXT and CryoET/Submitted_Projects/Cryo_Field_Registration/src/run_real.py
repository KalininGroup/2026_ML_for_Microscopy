"""Register the real cryoSXT / cryoET pairs (n = 3 slabs).

Three registrations per slab:
  A  SXT tomogram z-projection  ->  SXT mosaic      (same modality, calibrates the
                                                     mosaic pixel size from the
                                                     tomogram's 40.0 nm voxel)
  B  cryoET SearchMap           ->  SXT mosaic      (cross-modal, the hard one)
  C  cryoET SearchMap           ->  SXT tomogram    (cross-modal, direct)
and two independent checks:
  loop closure   B vs (A o C), residual in nm
  cross-slab     3x3 score matrix, the diagonal must win (n = 9)

Writes results/real_pairs.json, results/crossslab.json and npz files of the
registered image pairs for the figures.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import micro_reg as mr  # noqa: E402
import plant as pl  # noqa: E402

RES = os.path.join(ROOT, "results")
D = os.path.join(ROOT, "data")

SLABS = {
    "10": dict(
        mosaic="2D-cryoSXT-Data/2D-cryoSXT-Data/g1-work-slab10-X-ray-mosaic_Export.tif",
        tomo="3D-cryoSXT-Data/3D-cryoSXT-Data/g1-worm-slab10-tomo--45to45@2_0.5sec_46p_rec.mrc",
        et="2D-cryoET-Data/2D-cryoET-Data/Slab10/SearchMap_20251215_101716.tif"),
    "11": dict(
        mosaic="2D-cryoSXT-Data/2D-cryoSXT-Data/g1-work-slab11-X-ray-mosaic_Export.tif",
        tomo="3D-cryoSXT-Data/3D-cryoSXT-Data/g1-worm-slab11-tomo--45to45@2_0.5sec_46p_bin4_rec.mrc",
        et="2D-cryoET-Data/2D-cryoET-Data/Slab11/SearchMap_20251215_114840.tif"),
    "15": dict(
        mosaic="2D-cryoSXT-Data/2D-cryoSXT-Data/g1-work-slab15-X-ray-mosaic_Export.tif",
        tomo="3D-cryoSXT-Data/3D-cryoSXT-Data/g1-worm-slab15-tomo--45to45@2_0.5sec_46p_rec_bin4.mrc",
        et="2D-cryoET-Data/2D-cryoET-Data/Slab15/SearchMap_20251215_115848.tif"),
}

WORK = 420          # working long side, pixels, for the fixed image
WORK_MOV = 240      # working long side for the moving image


def _fit(img, mask, size):
    ys, xs = np.where(mask)
    if len(ys) == 0:
        raise RuntimeError("empty mask")
    img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    f = max(img.shape) / float(size)
    if f > 1.0:
        img = ndi.zoom(img, 1.0 / f, order=1, prefilter=False)
        mask = ndi.zoom(mask.astype(np.float32), 1.0 / f, order=1,
                        prefilter=False) > 0.8
    return img.astype(np.float32), mask, float(max(f, 1.0))


def _decimate(img, size):
    """Decimate before masking: content_mask's morphology on the native 6622^2
    mosaic costs about a minute and buys nothing at the working resolution."""
    k = max(1, int(max(img.shape) // (3 * size)))
    return img[::k, ::k], float(k)


def load_mosaic(slab, size=WORK):
    img = mr.read_tiff_gray(os.path.join(D, SLABS[slab]["mosaic"]))
    img, k = _decimate(img, size)
    m = mr.content_mask(img)
    out, msk, f = _fit(img, m, size)
    return out, msk, f * k


def load_et(slab, size=WORK_MOV):
    img = mr.read_tiff_gray(os.path.join(D, SLABS[slab]["et"]))
    img, k = _decimate(img, size)
    m = mr.content_mask(img)
    out, msk, f = _fit(img, m, size)
    return out, msk, f * k


def load_tomo_proj(slab, size=WORK_MOV):
    vol, vox = mr.read_mrc(os.path.join(D, SLABS[slab]["tomo"]))
    nz = vol.shape[0]
    a, b = nz // 3, 2 * nz // 3
    proj = vol[a:b].mean(0).astype(np.float32)
    m = np.ones(proj.shape, bool)
    img, msk, f = _fit(proj, m, size)
    return img, msk, f, float(vox[0])


def band(img, mask):
    return mr.bandpass(img, mask, lo=1.5, hi=25.0)


def do_reg(fixed, fmask, moving, mmask, scale_lo, scale_hi, n_scales,
           descriptor="mind", coarse_dtheta=10.0, top_k=10, tag=""):
    t0 = time.time()
    best = mr.register_pyramid(
        band(fixed, fmask), band(moving, mmask), fmask, mmask,
        coarse_size=200, coarse_dtheta=coarse_dtheta, scale_lo=scale_lo,
        scale_hi=scale_hi, n_scales=n_scales, top_k=top_k,
        fine_descriptor=descriptor, fine_size=max(fixed.shape),
    )
    ff, ffm, mf, mfm = best.pop("_fine_images")
    q, nq = mr.quadrant_consistency(ff, mf, ffm, mfm, best, descriptor=descriptor)
    mh, th, sh = pl.decompose(best["affine"])
    return dict(
        tag=tag, descriptor=descriptor, seconds=round(time.time() - t0, 1),
        mirror=bool(mh), theta_deg=round(th, 3), scale=round(sh, 5),
        shift=[int(v) for v in best["shift"]],
        score=round(best["score"], 4), psr=round(best["psr"], 2),
        margin=round(best["margin"], 4), quad_rms_px=round(q, 2), n_quad=nq,
        verdict=mr.verdict(best["psr"], best["margin"], q),
        n_coarse=int(best["n_coarse"]),
        affine=[[round(float(v), 6) for v in row] for row in best["affine"]],
    )


def run_slab(slab, with_ablation=True):
    """All registrations for one slab. Written to its own JSON so that the three
    slabs can run as three concurrent processes on a 3-core budget."""
    out = {"working_px_fixed": WORK, "working_px_moving": WORK_MOV, "slabs": {}}
    store = {}
    for slab in [slab]:
        mos, mosm, mos_f = load_mosaic(slab)
        et, etm, et_f = load_et(slab)
        tp, tpm, tp_f, vox_A = load_tomo_proj(slab)
        tomo_nm = vox_A / 10.0 * tp_f   # nm per working pixel of the projection
        rec = dict(mosaic_shape=list(mos.shape), et_shape=list(et.shape),
                   tomo_shape=list(tp.shape), tomo_voxel_nm=round(vox_A / 10.0, 3),
                   tomo_working_nm_per_px=round(tomo_nm, 3),
                   mosaic_downsample=round(mos_f, 3),
                   et_downsample=round(et_f, 3), tomo_downsample=round(tp_f, 3))

        # A: tomogram projection -> mosaic (same modality)
        A = do_reg(mos, mosm, tp, tpm, 0.20, 3.0, 13, tag=f"A_tomo2mosaic_slab{slab}")
        rec["A_tomo_to_mosaic"] = A
        # calibration: one mosaic working px = tomo_nm / scale
        rec["mosaic_nm_per_working_px_from_A"] = round(tomo_nm / A["scale"], 2)
        rec["mosaic_nm_per_native_px_from_A"] = round(tomo_nm / A["scale"] / mos_f, 3)

        # B: cryoET search map -> mosaic (cross-modal)
        B = do_reg(mos, mosm, et, etm, 0.20, 3.0, 13, tag=f"B_et2mosaic_slab{slab}")
        rec["B_et_to_mosaic"] = B
        rec["et_nm_per_working_px_from_B"] = round(
            (tomo_nm / A["scale"]) / B["scale"], 2)

        # C: cryoET search map -> tomogram projection (cross-modal, direct)
        C = do_reg(tp, tpm, et, etm, 0.20, 3.0, 13, tag=f"C_et2tomo_slab{slab}")
        rec["C_et_to_tomo"] = C

        # ablations on the hard pair B: same search, weaker descriptors
        if with_ablation:
            rec["B_ablation_gradmag"] = do_reg(mos, mosm, et, etm, 0.20, 3.0, 13,
                                               descriptor="gradmag",
                                               tag=f"B_gradmag_slab{slab}")
            rec["B_ablation_intensity"] = do_reg(mos, mosm, et, etm, 0.20, 3.0, 13,
                                                 descriptor="intensity",
                                                 tag=f"B_intensity_slab{slab}")

        # loop closure: B should equal A o C
        A_m = np.array(A["affine"])
        C_m = np.array(C["affine"])
        B_m = np.array(B["affine"])
        loop = A_m @ C_m
        rec["loop_closure_px"] = round(
            pl.corner_rmse(B_m, loop, tuple(et.shape)), 2)
        rec["loop_closure_nm"] = round(
            rec["loop_closure_px"] * rec["mosaic_nm_per_working_px_from_A"], 1)
        out["slabs"][slab] = rec
        store[slab] = dict(mos=mos, mosm=mosm, et=et, etm=etm, tp=tp, tpm=tpm)
        print(f"slab {slab}: A scale={A['scale']:.4f} verdict={A['verdict']} | "
              f"B verdict={B['verdict']} psr={B['psr']} | C verdict={C['verdict']} | "
              f"loop={rec['loop_closure_px']} px", flush=True)

    with open(os.path.join(RES, f"real_slab{slab}.json"), "w") as f:
        json.dump(out, f, indent=1)
    np.savez_compressed(os.path.join(RES, f"images_slab{slab}.npz"),
                        **{n: store[slab][n] for n in ("mos", "et", "tp")})
    return out


def main():
    os.makedirs(RES, exist_ok=True)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--slab", default=None)
    a = ap.parse_args()
    if a.slab:
        run_slab(a.slab)
        return
    merged = {"working_px_fixed": WORK, "working_px_moving": WORK_MOV, "slabs": {}}
    for slab in SLABS:
        p = os.path.join(RES, f"real_slab{slab}.json")
        if os.path.exists(p):
            merged["slabs"].update(json.load(open(p))["slabs"])
        else:
            run_slab(slab)
            merged["slabs"].update(json.load(open(p))["slabs"])
    with open(os.path.join(RES, "real_pairs.json"), "w") as f:
        json.dump(merged, f, indent=1)
    print(f"merged {len(merged['slabs'])} slabs")


if __name__ == "__main__":
    main()
