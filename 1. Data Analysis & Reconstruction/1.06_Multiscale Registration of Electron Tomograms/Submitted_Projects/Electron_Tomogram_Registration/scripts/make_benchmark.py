"""Ground-truth benchmark and null test for the high -> medium joint fit.

There is no ground truth for the real tomograms, so this script makes two test sets:

1. Synthetic high-mag tomograms with a KNOWN pose. Each is cut from the medium-mag
   tomogram (use a different reconstruction than the one aligned against, e.g. the
   deconvolved one, so the noise is not identical), at a random position, depth, rotation,
   tilt and scale drawn from the real shared geometry, on the 11 A high-mag grid. To look
   like real high-mag data it gets
     - sub-40 A detail, with the share of fine-scale variance measured on a real high-mag tomogram,
     - independent noise at the scales the search uses (1 and 3 medium voxels), its level
       chosen per tomogram so that the NCC at the true pose hits a target (--target-ncc;
       the real placements have 0.34-0.49), which is the difficulty knob,
     - a missing wedge (+-60 deg tilt about y).
   truth.json holds the true matrices; run_joint_fit.py --reference truth.json then reports
   the true error (vs_reference_nm).

   Harder variant (--distort, --dose, a shallow --z-range): each synthetic tomogram is also bent
   by a smooth random displacement field (up to --distort high-mag voxels), loses fine detail and
   local contrast like radiation damage (Gaussian blur up to --dose voxels, +-15% smooth contrast
   field), and can sit at the top of the volume, so the box overhangs it like the real uncertain ones.

2. Null tomograms that cannot match anywhere: every real high-mag tomogram mirrored in x,
   and rotated by 90 deg in-plane (the joint fit only searches +-3 deg around the shared
   angle and does not mirror). Their margins and labels give the false-match rate.

    python scripts/make_benchmark.py --source medium_deconv.mrc --target medium_isonet.mrc \
        --high-real "data/high_isonet/*.mrc" --free-results results/v5_free_isonet/results.json \
        --out bench --shard 0 --nshards 4
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter

from hackathon_alignment.align import (
    bandpass,
    downsample,
    homogeneous,
    rotation_zyx,
    score_terms,
    shared_parameters,
    standardize,
    voxel_size_zyx,
)
from hackathon_alignment.export import write_mrc
from hackathon_alignment.utils import get_mrc_stack

HIGH_SHAPE = (68, 552, 552)
V_HIGH = 11.0


def missing_wedge(vol: np.ndarray, max_tilt_deg: float = 60.0) -> np.ndarray:
    """Remove the Fourier cone around kz that a +-max_tilt tilt series about y never samples."""
    F = np.fft.rfftn(vol)
    kz = np.fft.fftfreq(vol.shape[0])[:, None, None]
    kx = np.fft.rfftfreq(vol.shape[2])[None, None, :]
    keep = np.abs(kz) <= np.tan(np.deg2rad(max_tilt_deg)) * np.abs(kx) + 1e-9
    keep = np.broadcast_to(keep, F.shape)
    return np.fft.irfftn(F * keep, s=vol.shape, axes=(0, 1, 2)).astype(np.float32)


def lowres_fraction(real: np.ndarray, scale: float) -> float:
    """Share of a real high-mag tomogram's variance at scales the medium grid can see."""
    r = standardize(real)
    sigma = (1.0 / scale - 1.0) / 2.0
    return float(np.clip(gaussian_filter(r, sigma).var() / r.var(), 0.05, 0.95))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="medium-mag MRC the synthetic tomograms are cut from")
    p.add_argument("--target", required=True, help="medium-mag MRC the joint fit aligns against (for the true NCC)")
    p.add_argument("--high-real", required=True, help="glob of real high-mag tomograms (fine-detail level, null set)")
    p.add_argument("--free-results", required=True, help="free-fit results.json (shared geometry prior)")
    p.add_argument("--out", required=True)
    p.add_argument("--n-pos", type=int, default=8, help="synthetic tomograms per difficulty level")
    p.add_argument("--target-ncc", type=float, nargs="+", default=[0.45, 0.35, 0.25],
                   help="NCC at the true pose, one difficulty level each (real placements: 0.34-0.49)")
    p.add_argument("--z-range", type=float, nargs=2, default=[3.0, 25.0],
                   help="medium-mag z of the synthetic centres (real placements: 2-26)")
    p.add_argument("--distort", type=float, default=0.0, help="max smooth displacement, high-mag voxels (harder set)")
    p.add_argument("--dose", type=float, default=0.0, help="max extra blur sigma, high-mag voxels (harder set)")
    p.add_argument("--prefix", default="bench", help="name prefix of the synthetic tomograms")
    p.add_argument("--no-null", action="store_true")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    out = Path(args.out)
    (out / "tomograms").mkdir(parents=True, exist_ok=True)
    reals = sorted(glob.glob(args.high_real))
    v_med = voxel_size_zyx(args.target)
    s = V_HIGH / float(v_med[0])  # 0.275
    prior = shared_parameters(json.loads(Path(args.free_results).read_text()))

    # every item is drawn in a fixed order from one seed, so all shards agree; each shard writes its share
    rng = np.random.default_rng(args.seed)
    items = []
    for lev in args.target_ncc:
        for k in range(args.n_pos):
            items.append({
                "name": f"{args.prefix}_c{round(lev * 100):02d}_{k:02d}", "kind": "synthetic", "level": lev,
                "angle": prior["angle"] + rng.normal(0, prior["angle_sd"]),
                "tilt_y": prior["tilt_y"] + rng.normal(0, prior["tilt_y_sd"]),
                "tilt_x": prior["tilt_x"] + rng.normal(0, prior["tilt_x_sd"]),
                "rel_scale": prior["rel_scale"] * (1 + rng.normal(0, prior["rel_scale_sd"])),
                "center": [rng.uniform(*args.z_range), rng.uniform(100, 1022), rng.uniform(100, 1022)],
                "seed": int(rng.integers(1 << 31)),
            })
    if not args.no_null:
        for rp in reals:
            ts = Path(rp).stem.split("ts_")[1][:3]
            items += [{"name": f"null_mirror_{ts}", "kind": "null", "op": "mirror", "real": rp},
                      {"name": f"null_rot90_{ts}", "kind": "null", "op": "rot90", "real": rp}]
    mine = [it for i, it in enumerate(items) if i % args.nshards == args.shard]
    print(f"{len(items)} items, shard {args.shard}/{args.nshards}: {len(mine)}", flush=True)

    truth = {}
    if any(it["kind"] == "synthetic" for it in mine):
        src = np.asarray(get_mrc_stack(args.source), np.float32)
        tgt = standardize(bandpass(np.asarray(get_mrc_stack(args.target), np.float32), 1.0, 10.0))
        f_low = lowres_fraction(np.asarray(get_mrc_stack(reals[0]), np.float32), s)
        print(f"fine-detail model: {f_low:.2f} of real high-mag variance is at medium-visible scales", flush=True)
        c_high = (np.asarray(HIGH_SHAPE, float) - 1) / 2
        c_t = (np.asarray(downsample(np.zeros(HIGH_SHAPE, np.float32), [s] * 3).shape, float) - 1) / 2

    for it in mine:
        if it["kind"] == "synthetic":
            r = np.random.default_rng(it["seed"])
            A = it["rel_scale"] * rotation_zyx(it["angle"], it["tilt_y"], it["tilt_x"])
            t = np.asarray(it["center"], float)
            M = homogeneous(A, t - A @ c_t) @ np.diag([s, s, s, 1.0])  # same convention as the fit
            base = affine_transform(src, M[:3, :3], offset=M[:3, 3], output_shape=HIGH_SHAPE, order=1,
                                    cval=float(src.mean()))
            damage = {}
            if args.distort > 0:  # smooth bending, zero on average so the rigid truth still holds
                from scipy.ndimage import map_coordinates

                amp = r.uniform(0.5, 1.0) * args.distort
                disp = []
                for _ in range(3):
                    d = gaussian_filter(r.standard_normal(HIGH_SHAPE).astype(np.float32), 30.0)
                    d -= d.mean()
                    disp.append(d * (amp / (np.abs(d).max() + 1e-9)))
                grid = np.indices(HIGH_SHAPE, dtype=np.float32)
                base = map_coordinates(base, [g + dd for g, dd in zip(grid, disp)], order=1, mode="nearest")
                damage["distort_vox"] = float(amp)
            if args.dose > 0:  # radiation damage: fine detail lost, contrast varies smoothly
                sig = r.uniform(0.3, 1.0) * args.dose
                base = gaussian_filter(base, sig)
                fld = gaussian_filter(r.standard_normal(HIGH_SHAPE).astype(np.float32), 40.0)
                base = base * (1 + 0.15 * fld / (np.abs(fld).max() + 1e-9))
                damage["dose_sigma_vox"] = float(sig)
            noise = lambda sig: standardize(gaussian_filter(r.standard_normal(HIGH_SHAPE).astype(np.float32), sig))  # noqa: E731
            lf = standardize(noise(1.0 / s) + noise(3.0 / s))  # 1 and 3 medium voxels
            fine = noise(0.8)
            if "dose_sigma_vox" in damage:
                fine = standardize(gaussian_filter(fine, damage["dose_sigma_vox"]))
            b = standardize(base)

            def make(lam: float) -> tuple[np.ndarray, float]:
                v = missing_wedge(np.sqrt(f_low) * standardize(b + lam * lf) + np.sqrt(1 - f_low) * fine)
                tm = standardize(bandpass(downsample(v, [s] * 3), 1.0, 10.0))
                return v, score_terms(tgt, tm, A, t, c_t)["ncc"]

            lo_l, hi_l = 0.0, 1.0
            while make(hi_l)[1] > it["level"] and hi_l < 64:  # bracket, then bisect (NCC falls with noise)
                lo_l, hi_l = hi_l, hi_l * 2
            for _ in range(10):
                mid = (lo_l + hi_l) / 2
                lo_l, hi_l = (mid, hi_l) if make(mid)[1] > it["level"] else (lo_l, mid)
            vol, true_ncc = make((lo_l + hi_l) / 2)
            it["noise"] = (lo_l + hi_l) / 2
            write_mrc(out / "tomograms" / f"{it['name']}.mrc", vol, V_HIGH)
            truth[it["name"]] = {"matrix": M.tolist(), "reliability": "truth", "level": it["level"],
                                 "true_ncc": true_ncc, "noise": it["noise"], **damage,
                                 **{k: it[k] for k in ("angle", "tilt_y", "tilt_x", "rel_scale", "center")}}
            print(f"{it['name']}: centre {np.round(t, 1).tolist()} angle {it['angle']:.2f} "
                  f"noise {it['noise']:.2f} true NCC {true_ncc:.3f}", flush=True)
        else:
            real = np.asarray(get_mrc_stack(it["real"]), np.float32)
            vol = real[:, :, ::-1] if it["op"] == "mirror" else np.rot90(real, 1, axes=(1, 2))
            write_mrc(out / "tomograms" / f"{it['name']}.mrc", np.ascontiguousarray(vol), voxel_size_zyx(it["real"]))
            print(f"{it['name']}: {it['op']} of {Path(it['real']).name}", flush=True)
    (out / f"truth_shard{args.shard}.json").write_text(json.dumps(truth, indent=1))
    (out / f"items_shard{args.shard}.json").write_text(json.dumps(mine, indent=1, default=str))


if __name__ == "__main__":
    main()
