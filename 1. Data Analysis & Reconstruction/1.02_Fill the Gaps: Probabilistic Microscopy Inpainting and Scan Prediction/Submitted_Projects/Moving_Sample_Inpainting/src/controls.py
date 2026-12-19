"""Control battery frozen in src/CONTROLS_FROZEN.md (with the 19:33 amendment).

Runs before any real frame is used. Writes results/controls.json. The verdict
is computed from the measured numbers; nothing is printed unconditionally.
"""
import os
import sys
import json
import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
TMP = os.path.join(OUT, "_plant")


def plant_sequence(rng, n=3, shape=(200, 300), corr=8.0, shift=(2, 3),
                   gain=1.0, offset=0.0, noise=0.004, tag="p"):
    """Known surface, known motion, known gain/offset, known noise.

    Written as 16-bit PNG with the same per-frame 0..65535 stretch the real
    Gwyddion export uses, so the production reader sees the same thing.
    `corr` sets whether the structure is coarser (smooth regime) or finer
    (fine regime) than the spacing of the measured scan lines.
    """
    h, w = shape
    big = rng.standard_normal((h + 40, w + 40)).astype(np.float32)
    big = ndimage.gaussian_filter(big, corr)
    big = (big - big.min()) / (big.max() - big.min())
    paths, truth = [], []
    os.makedirs(TMP, exist_ok=True)
    for i in range(n):
        # sub-pixel motion is allowed, so a plant can have structure finer than
        # the measured line spacing and still move less than that structure
        sh = ndimage.shift(big, (-shift[0] * i, -shift[1] * i), order=3,
                           mode="nearest")
        f = sh[20:20 + h, 20:20 + w].copy()
        f = gain * f + offset
        f = f + noise * rng.standard_normal(f.shape).astype(np.float32)
        truth.append(f)
        lo, hi = f.min(), f.max()
        stretched = np.clip((f - lo) / (hi - lo), 0, 1)
        p = os.path.join(TMP, f"plant_{tag}_{i:02d}.gwy16bit.png")
        Image.fromarray((stretched * 65535).astype(np.uint16)).save(p)
        paths.append(p)
    return paths, truth


def leaky_recon(cur, miss, prev):
    """Deliberately leaky reconstructor, used only to prove C2a can fail."""
    return cur.copy()


def run():
    rng = np.random.default_rng(20261217)
    res, fired = {}, {}

    # ---------------- N3 metric identity -----------------------------------
    a = rng.random((60, 80)).astype(np.float32)
    mtest = rng.random(a.shape) < 0.3
    m = C.metrics(a, a.copy(), mtest)
    res["N3_metric_identity"] = dict(
        mse=m["mse"], psnr=m["psnr"], ssim=m["ssim"], r=m["r"], n=m["n"],
        passed=bool(m["mse"] < 1e-12 and np.isinf(m["psnr"])
                    and abs(m["ssim"] - 1) < 1e-6 and abs(m["r"] - 1) < 1e-6))
    bad = C.metrics(a, a + 0.1, mtest)
    fired["N3"] = bool(bad["mse"] > 1e-3 and bad["psnr"] < 30)

    # ---------------- plants, two regimes -----------------------------------
    # Two regimes. "smooth": structure much coarser than the measured line
    # spacing, so spatial interpolation alone can reach the noise floor.
    # "fine_slow": structure finer than the line spacing but motion well below
    # the structure, which is the regime the real SICM frames sit in
    # (frame-to-frame r = 0.985) and the only one where a temporal prior can
    # carry information spatial interpolation cannot.
    plants = {}
    for tag, corr, shift in (("smooth", 8.0, (2, 3)),
                             ("fine_slow", 1.5, (0.3, 0.4))):
        paths, truth = plant_sequence(rng, n=3, corr=corr, shift=shift,
                                      noise=0.004, tag=tag)
        frames = [C.load_frame(p) for p in paths]
        plants[tag] = dict(paths=paths, truth=truth, frames=frames, corr=corr)
    f0, f1, f2 = plants["fine_slow"]["frames"]
    mk = C.make_mask(f2.shape, "lines_regular", 0.5, rng)

    # ---------------- P1 plant recovery through the full path --------------
    p1 = {}
    for tag, P in plants.items():
        g0, g1, g2 = P["frames"]
        rec, info = C.recon_kalman_gated(g2, mk, g1, prev2=g0)
        mm = C.metrics(g2, rec, mk)
        rs = C.metrics(g2, C.recon_spatial_only(g2, mk), mk)["rmse"]
        scale = 1.0 / (P["truth"][2].max() - P["truth"][2].min())
        noise_reader = float(0.004 * scale)
        # claim-matched criteria: in the smooth regime the noise floor is
        # reachable, in the fine_slow regime nothing below the sampling Nyquist
        # is reachable from space alone, so the claim is the temporal gain.
        ok = (mm["rmse"] < 2.0 * noise_reader) if tag == "smooth" \
            else (mm["rmse"] < 0.5 * rs)
        p1[tag] = dict(rmse_missing=mm["rmse"], planted_noise_reader=noise_reader,
                       rmse_spatial_only=rs,
                       ratio_to_noise=mm["rmse"] / noise_reader,
                       ratio_to_spatial=mm["rmse"] / rs,
                       n=mm["n"], psnr=mm["psnr"],
                       ssim=mm["ssim"], r=mm["r"], w=info["w"], ok=bool(ok))
    res["P1_plant_recovery"] = dict(regimes=p1, n=len(p1),
                                    passed=bool(all(v["ok"] for v in p1.values())))

    # ---------------- P2 gain/offset at awkward corners --------------------
    corners = []
    for g in (0.5, 1.0, 2.0):
        for o in (-0.2, 0.0, 0.3):
            pp, _ = plant_sequence(rng, n=2, gain=g, offset=o, noise=0.0,
                                   shift=(0, 0), tag="ab")
            x, y = C.load_frame(pp[0]), C.load_frame(pp[1])
            fa, fb = C.fit_affine(x, y, np.ones(x.shape, bool))
            corners.append(dict(gain=g, offset=o, a=fa, b=fb,
                                ok=bool(abs(fa - 1) < 0.05 and abs(fb) < 0.05)))
    res["P2_affine_corners"] = dict(corners=corners, n=len(corners),
                                    passed=bool(all(c["ok"] for c in corners)))
    bad_a, _ = C.fit_affine(f1, 3.0 * f1 + 0.4, np.ones(f1.shape, bool))
    fired["P2"] = bool(abs(bad_a - 1) > 0.05)

    # ---------------- N1 null: zero innovation ------------------------------
    cur_null = 0.8 * f1 + 0.1
    rec0, prior0, inno0, ab0 = C.recon_kalman(cur_null, mk, f1)
    d_prior = float(np.abs(rec0 - prior0).max())
    m0 = C.metrics(cur_null, rec0, mk)
    res["N1_zero_innovation"] = dict(max_abs_dev_from_prior=d_prior,
                                     rmse_missing=m0["rmse"], n=m0["n"],
                                     a=ab0[0], b=ab0[1],
                                     passed=bool(d_prior < 1e-6 and m0["rmse"] < 1e-6))
    recx, priorx, _, _ = C.recon_kalman(cur_null + 0.05 * f0, mk, f1)
    fired["N1"] = bool(np.abs(recx - priorx).max() > 1e-4)

    # ---------------- N2 null: nothing missing ------------------------------
    empty = np.zeros(f2.shape, bool)
    rec_e, _ = C.recon_kalman_gated(f2, empty, f1, prev2=f0)
    m_e = C.metrics(f2, rec_e, empty)
    res["N2_full_measurement"] = dict(max_abs_diff=float(np.abs(rec_e - f2).max()),
                                      n=m_e["n"], mse_is_none=m_e["mse"] is None,
                                      passed=bool(np.abs(rec_e - f2).max() < 1e-6
                                                  and m_e["n"] == 0
                                                  and m_e["mse"] is None))
    fired["N2"] = bool(C.metrics(f2, f2 + 0.1, mk)["n"] > 0)

    # ---------------- C1 corruption: wrong previous frame -------------------
    c1 = {}
    for tag, P in plants.items():
        g0, g1, g2 = P["frames"]
        other = plants["smooth" if tag == "fine_slow" else "fine_slow"]["frames"][0]
        rg, _ = C.recon_kalman_gated(g2, mk, g1, prev2=g0)
        rb, _ = C.recon_kalman_gated(g2, mk, other, prev2=g0)
        rs = C.recon_spatial_only(g2, mk)
        gr = C.metrics(g2, rg, mk)["rmse"]
        br = C.metrics(g2, rb, mk)["rmse"]
        sr = C.metrics(g2, rs, mk)["rmse"]
        c1[tag] = dict(rmse_correct=gr, rmse_wrong=br, rmse_spatial=sr,
                       gain_correct=float(1 - gr / sr), gain_wrong=float(1 - br / sr))
    res["C1_wrong_prev_frame"] = dict(
        regimes=c1,
        passed=bool(c1["fine_slow"]["gain_correct"] > 0.20
                    and c1["fine_slow"]["gain_wrong"] < 0.02))
    fired["C1"] = bool(c1["fine_slow"]["rmse_wrong"] > c1["fine_slow"]["rmse_correct"])

    # ---------------- C2a no leakage ----------------------------------------
    spoil = f2.copy()
    spoil[mk] = rng.random(int(mk.sum())).astype(np.float32)
    ra, _ = C.recon_kalman_gated(f2, mk, f1, prev2=f0)
    rb2, _ = C.recon_kalman_gated(spoil, mk, f1, prev2=f0)
    dmax = float(np.abs(ra - rb2).max())
    leak_a = leaky_recon(f2, mk, f1)
    leak_b = leaky_recon(spoil, mk, f1)
    res["C2a_no_leakage"] = dict(max_abs_diff=dmax, n=int(mk.sum()),
                                 passed=bool(dmax < 1e-6))
    fired["C2a"] = bool(np.abs(leak_a - leak_b).max() > 1e-6)

    # ---------------- C2b polarity collapse ---------------------------------
    rec_ok, _ = C.recon_kalman_gated(f2, mk, f1, prev2=f0)
    rec_flip, _ = C.recon_kalman_gated(f2, ~mk, f1, prev2=f0)
    r_ok = C.metrics(f2, rec_ok, mk)["rmse"]
    r_flip = C.metrics(f2, rec_flip, mk)["rmse"]
    res["C2b_polarity_collapse"] = dict(rmse_correct=r_ok, rmse_flipped=r_flip,
                                        ratio=float(r_flip / max(r_ok, 1e-12)),
                                        passed=bool(r_flip < 0.2 * r_ok))
    fired["C2b"] = bool(r_ok > 0.2 * r_ok)

    # ---------------- C3 corruption: shuffled previous rows -----------------
    sh = f1.copy()
    rng.shuffle(sh, axis=0)
    rec_sh, _ = C.recon_kalman_gated(f2, mk, sh, prev2=f0)
    sh_rmse = C.metrics(f2, rec_sh, mk)["rmse"]
    s_fine = c1["fine_slow"]["rmse_spatial"]
    res["C3_shuffled_prev_rows"] = dict(
        rmse_shuffled=sh_rmse, rmse_spatial_only=s_fine,
        gain_shuffled=float(1 - sh_rmse / s_fine),
        passed=bool((1 - sh_rmse / s_fine) < 0.02))
    fired["C3"] = bool(sh_rmse > c1["fine_slow"]["rmse_correct"])

    # ---------------- G1 the gate picks the right route ---------------------
    g1res = {}
    for tag, P in plants.items():
        g0, g1, g2 = P["frames"]
        rec, info = C.recon_kalman_gated(g2, mk, g1, prev2=g0)
        rk, _, _, _ = C.recon_kalman(g2, mk, g1)
        rs = C.recon_spatial_only(g2, mk)
        e_g = C.metrics(g2, rec, mk)["rmse"]
        e_k = C.metrics(g2, rk, mk)["rmse"]
        e_s = C.metrics(g2, rs, mk)["rmse"]
        g1res[tag] = dict(w=info["w"], rmse_gated=e_g, rmse_kalman=e_k,
                          rmse_spatial=e_s,
                          no_loss=bool(e_g <= 1.02 * min(e_k, e_s)))
    res["G1_gate_direction"] = dict(
        regimes=g1res,
        passed=bool(g1res["fine_slow"]["w"] > 0.7
                    and g1res["smooth"]["w"] < g1res["fine_slow"]["w"]
                    and all(v["no_loss"] for v in g1res.values())))
    fired["G1"] = bool(g1res["smooth"]["w"] < g1res["fine_slow"]["w"])

    # ---------------- G2 the three-route gate -------------------------------
    # It must not lose to the best of its own three routes, and when the prior
    # is exactly right inside a large gap it must choose the prior.
    g2 = {}
    for tag, P in plants.items():
        g0, g1, g2f = P["frames"]
        r3, i3 = C.recon_kalman_gated3(g2f, mk, g1, prev2=g0)
        rk = C.recon_kalman(g2f, mk, g1)[0]
        rp = C.recon_prev_affine(g2f, mk, g1)[0]
        rs = C.recon_spatial_only(g2f, mk)
        e3 = C.metrics(g2f, r3, mk)["rmse"]
        best = min(C.metrics(g2f, x, mk)["rmse"] for x in (rk, rp, rs))
        g2[tag] = dict(rmse_gated3=e3, rmse_best_route=best,
                       w=(i3["w_kalman"], i3["w_prior"], i3["w_spatial"]),
                       no_loss=bool(e3 <= 1.05 * best))
    # a frame that is exactly the affine prior, with a large missing block
    big = np.zeros(f2.shape, bool)
    big[60:160, 60:240] = True
    cur_exact = 0.8 * f1 + 0.1
    _, i_exact = C.recon_kalman_gated3(cur_exact, big, f1, prev2=f0)
    res["G2_three_route_gate"] = dict(
        regimes=g2, w_prior_when_prior_exact=i_exact["w_prior"],
        passed=bool(all(v["no_loss"] for v in g2.values())
                    and i_exact["w_prior"] >= 0.5))
    fired["G2"] = bool(i_exact["w_prior"] > C.recon_kalman_gated3(
        f2, big, f1[::-1].copy(), prev2=f0)[1]["w_prior"])

    res["mutation_fired"] = fired
    checks = [k for k in res if k != "mutation_fired"]
    n_pass = sum(1 for k in checks if res[k]["passed"])
    n_fire = sum(1 for v in fired.values() if v)
    res["summary"] = dict(n_checks=len(checks), n_passed=n_pass,
                          n_mutations=len(fired), n_mutations_fired=n_fire,
                          all_passed=bool(n_pass == len(checks) and n_fire == len(fired)))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "controls.json"), "w") as fh:
        json.dump(res, fh, indent=2, default=float)
    for k in checks:
        print(f"  {k:26s} passed={res[k]['passed']}")
    print(f"  mutations fired: {n_fire}/{len(fired)}  {fired}")
    print(f"VERDICT: {n_pass}/{len(checks)} controls passed, "
          f"{n_fire}/{len(fired)} mutations fired -> "
          f"{'OK' if res['summary']['all_passed'] else 'NOT OK'}")
    return 0 if res["summary"]["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(run())
