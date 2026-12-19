"""What our own atom finder (src/atom_finder.py) changes, and whether to trust it.

1. Synthetic: where the false detections are (split peaks next to a real atom,
   or spurious peaks far from any atom).
2. Digital twin (known truth): Si-C and C-C from our coordinates vs the truth
   -> bias of the finder itself.
3. Real movie: Si-C and C-C from our coordinates (bias-corrected), how many
   Si become 3-coordinated, where our extra atoms sit, and what happens at the
   label-audit sites of Step 14 (empty third sites next to 2-coordinated Si).
4. fig19: provided labels vs our finder(s) on the frame used in fig13.

Evaluates v1 and, if results/atom_finder_cnn_v2.pt exists, v2.
Usage: python src/atom_finder_eval.py <data_dir> <twin_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from atom_finder import SCALE, UNet, peaks, predict, synth  # noqa: E402
from label_audit_view import audit_frame  # noqa: E402
from twin_movie import L1_LAW, law_positions  # noqa: E402

ORANGE, CYAN, RED, GREEN = "#E07B39", "#4FC3F7", "#FF3B3B", "#7CFC00"
BOND = 1.95  # A, neighbour cut-off used everywhere in the project


def neighbours(rc):
    pairs = cKDTree(rc * SCALE).query_pairs(BOND, output_type="ndarray")
    nb = [[] for _ in rc]
    for a, b in pairs:
        nb[a].append(b); nb[b].append(a)
    return nb


def bonds(f):
    """Mean projected Si-C over 3-coordinated Si (3 C neighbours), all C-C distances, n 3-coord Si."""
    rc = f[:, :2]; cls = f[:, 2].astype(int); nb = neighbours(rc)
    sic, cc, n3 = [], [], 0
    for i in range(len(rc)):
        if cls[i] == 1 and len(nb[i]) == 3 and all(cls[j] == 0 for j in nb[i]):
            n3 += 1
            sic.append(np.mean([np.linalg.norm(rc[i] - rc[j]) * SCALE for j in nb[i]]))
        if cls[i] == 0:
            cc += [np.linalg.norm(rc[i] - rc[j]) * SCALE for j in nb[i] if j > i and cls[j] == 0]
    return sic, cc, n3


def movie(net, d):
    img = np.load(d / "3DStack13-1-exp.npy")[..., 0]
    raw = np.load(d / "3DStack13-1-coord.npy", allow_pickle=True)[()]
    keys = sorted(raw)
    return img, [raw[k] for k in keys], [peaks(predict(net, img[t].astype(np.float32))) for t in range(len(keys))]


def summary(frames):
    sic, cc, n3 = [], [], []
    for f in frames:
        a, b, n = bonds(f); sic += a; cc += b; n3.append(n)
    sic = np.array(sic)
    return dict(sic=float(sic.mean()), sic_sem=float(sic.std() / np.sqrt(len(sic))), sic_sd=float(sic.std()),
                n_sic=int(len(sic)), cc=float(np.mean(cc)), three_coord_si_per_frame=float(np.mean(n3)))


def matched_sic(ref, ours):
    """Si-C from our coordinates for Si that are 3-coordinated (3 C) in the reference labels and
    whose four atoms we all find within 0.5 A. ref: list of (rc, cls); ours: list of found arrays."""
    out = []
    for (rc, cls), o in zip(ref, ours):
        d, j = cKDTree(o[:, :2]).query(rc); ok = d * SCALE < 0.5
        nb = neighbours(rc)
        for i in np.where(cls == 1)[0]:
            if len(nb[i]) == 3 and all(cls[k] == 0 for k in nb[i]) and ok[[i] + nb[i]].all():
                out.append(np.mean([np.linalg.norm(o[j[i], :2] - o[j[k], :2]) for k in nb[i]]) * SCALE)
    out = np.array(out)
    return float(out.mean()), float(out.std() / np.sqrt(len(out))), int(len(out))


def main(data_dir, twin_dir, out_dir, sfx=""):
    net = UNet(); net.load_state_dict(torch.load(out_dir / "results" / f"atom_finder_cnn{sfx}.pt")); net.eval()
    res = {}
    # 1. synthetic false detections
    rng = np.random.default_rng(7); split = far = tot = 0
    for _ in range(60):
        img, _, pts, cls = synth(rng)
        f = peaks(predict(net, img))
        d, _ = cKDTree(pts).query(f[:, :2]); d *= SCALE
        fp = d >= 0.5; tot += len(f); split += int((fp & (d < 1.0)).sum()); far += int((d >= 1.0).sum())
    res["synthetic_false"] = dict(per_100_found_near_atom=100 * split / tot, per_100_found_far=100 * far / tot)
    # 2. twin: truth = law positions (Si neighbours at the law length, L1_LAW)
    _, tprov, tours = movie(net, twin_dir)
    tref = [law_positions(f)[:2] for f in tprov]
    t_sic = matched_sic(tref, tours)
    t_cc = summary(tours)["cc"] - summary([np.column_stack([rc, c]) for rc, c in tref])["cc"]
    res["twin"] = dict(truth_sic=L1_LAW, ours_sic=t_sic[0], ours_sic_err=t_sic[1], n=t_sic[2],
                       sic_bias=t_sic[0] - L1_LAW, cc_bias=t_cc)
    # 3. real
    img, prov, ours = movie(net, data_dir)
    r_sic = matched_sic([(f[:, :2], f[:, 2].astype(int)) for f in prov], ours)
    rp, ro = summary(prov), summary(ours)
    bias = res["twin"]["sic_bias"]
    res["real"] = dict(ours_sic=r_sic[0], ours_sic_err=r_sic[1], n=r_sic[2],
                       sic_corrected=r_sic[0] - bias, sic_corrected_err=float(np.hypot(r_sic[1], t_sic[1])),
                       cc_provided=rp["cc"], cc_ours_corrected=ro["cc"] - t_cc,
                       three_coord_si_per_frame=dict(provided=rp["three_coord_si_per_frame"],
                                                     ours=ro["three_coord_si_per_frame"]),
                       recall_of_labels=float(np.mean([(cKDTree(o[:, :2]).query(p[:, :2])[0] * SCALE < 0.5).mean()
                                                       for p, o in zip(prov, ours)])),
                       atoms_per_frame=dict(provided=float(np.mean([len(p) for p in prov])),
                                            ours=float(np.mean([len(o) for o in ours]))))
    # extras: where are atoms we find that the labels do not have?
    near = far_ = 0
    for p, o in zip(prov, ours):
        d, _ = cKDTree(p[:, :2]).query(o[:, :2]); d *= SCALE
        extra = d >= 0.5; near += int((extra & (d < BOND)).sum()); far_ += int((extra & (d >= BOND)).sum())
    res["real"]["extra_per_frame_bonded_to_label"] = near / len(prov)
    res["real"]["extra_per_frame_isolated"] = far_ / len(prov)
    # label-audit sites
    vals = []
    for t in range(10):
        c = prov[t][prov[t][:, 2] == 0][:200, :2]
        vals += list(map_coordinates(gaussian_filter(img[t].astype(float), 1.0), c.T, order=1))
    c_p5 = np.percentile(vals, 5)
    hit_m = n_m = hit_v = n_v = 0
    for t in range(len(prov)):
        missed, vac = audit_frame(img[t], prov[t], c_p5)
        tree = cKDTree(ours[t][:, :2])
        if len(missed):
            hit_m += int((tree.query(missed)[0] * SCALE < 0.5).sum()); n_m += len(missed)
        if len(vac):
            hit_v += int((tree.query(vac)[0] * SCALE < 0.5).sum()); n_v += len(vac)
    res["real"]["audit_C_like_sites_found"] = hit_m / max(n_m, 1)
    res["real"]["audit_vacuum_sites_found"] = hit_v / max(n_v, 1)
    res["real"]["audit_counts"] = dict(C_like=n_m, vacuum=n_v)
    (out_dir / "results" / f"atom_finder_eval{sfx}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return img, prov, ours, c_p5


def figure(img, prov, versions, c_p5, out_dir):
    """Panels: provided labels, then one per finder version (title, found coords per frame)."""
    best = max(range(len(prov)), key=lambda t: len(audit_frame(img[t], prov[t], c_p5)[0]))
    f = prov[best]
    missed, _ = audit_frame(img[best], f, c_p5)
    W = int(50 / SCALE)
    centre = missed[np.argmax([np.sum(np.linalg.norm(missed - m, axis=1) < W / 2) for m in missed])]
    r0 = int(np.clip(centre[0] - W / 2, 0, img.shape[1] - W)); c0 = int(np.clip(centre[1] - W / 2, 0, img.shape[2] - W))
    crop = img[best, r0:r0 + W, c0:c0 + W]
    sel = lambda p: (p[:, 0] >= r0) & (p[:, 0] < r0 + W) & (p[:, 1] >= c0) & (p[:, 1] < c0 + W)
    panels = [("provided labels", f, missed, RED, "empty site that looks like a C atom", None)]
    for title, found in versions:
        o = found[best]
        d, _ = cKDTree(f[:, :2]).query(o[:, :2]); new = d * SCALE >= 0.5
        d2, _ = cKDTree(o[:, :2]).query(f[:, :2]); lost = d2 * SCALE >= 0.5
        panels.append((title, o, o[new & sel(o), :2], GREEN, "atom we find, not in the labels", lost))
    fig, axs = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 7))
    for ax, (lab, P, extra, ecol, elab, lost) in zip(axs, panels):
        ax.imshow(crop, cmap="gray", vmax=np.percentile(crop, 99.5)); ax.axis("off")
        C = P[P[:, 2] == 0, :2]; S = P[P[:, 2] == 1, :2]
        for Q, col, s in ((C, CYAN, 6), (S, ORANGE, 26)):
            m = sel(Q); ax.scatter(Q[m, 1] - c0, Q[m, 0] - r0, s=s, color=col, lw=0)
        m = sel(extra)
        ax.scatter(extra[m, 1] - c0, extra[m, 0] - r0, s=150, facecolors="none", edgecolors=ecol, lw=1.8,
                   label=f"{elab} ({m.sum()})")
        if lost is not None:
            mm = lost & sel(f)
            ax.scatter(f[mm, 1] - c0, f[mm, 0] - r0, s=60, marker="x", color="white", lw=1.2,
                       label=f"labelled atom we do not find ({mm.sum()})")
        ax.scatter([], [], s=6, color=CYAN, label="C"); ax.scatter([], [], s=26, color=ORANGE, label="Si")
        ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(W - 0.5, -0.5)
        ax.legend(loc="lower left", fontsize=8.5, framealpha=0.85); ax.set_title(f"{lab} (frame {best}, 5 × 5 nm)", fontsize=12)
    fig.tight_layout(); fig.savefig(out_dir / "figures" / "fig19_atom_finder_before_after.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    d, tw, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    img, prov, v1, c_p5 = main(d, tw, out)
    versions = [("our U-Net v1 (smooth contamination)", v1)]
    if (out / "results" / "atom_finder_cnn_v2.pt").exists():
        versions.append(("our U-Net v2 (amorphous contamination)", main(d, tw, out, "_v2")[2]))
    figure(img, prov, versions, c_p5, out)
