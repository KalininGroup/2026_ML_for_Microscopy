"""Overlay the gap particle's true silhouette (from the mesh) on a clean frame."""
import sys, json
import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull
from plab import PAGE, setup, frame
from semhunt.pagesim.page import PageSim
from semhunt import physics as ph
JS = """(at) => { const out = []; window.__scene.traverse(o => { const g = o.geometry; if (!g || !g.attributes || !g.attributes.position) return;
  const p = g.attributes.position.array; for (let i = 0; i < p.length; i += 3) { const dx = p[i] - at[0], dz = p[i + 2] - at[2];
  if (Math.abs(dx) < 0.6 && Math.abs(dz) < 0.6 && p[i + 1] > 0.001 && p[i + 1] < 1.2) out.push([p[i], p[i + 1], p[i + 2]]); } }); return out; }"""
Z = [0.0, 0.0]
out = sys.argv[2]
tiles = []
with PageSim(sys.argv[1]) as sim:
    for seed in (801, 802, 803, 805, 806, 814):
        ch = setup(sim, "gap-particle", seed, dust=0.0, hidden={"A0": Z, "P0": Z, "SC0": Z, "G0": Z, "GS0": Z, "gunAligned": True}, astig=(0.0, 0.0))
        at = ch["truth"]["defects"][0]["at"]
        P = np.unique(np.round(np.array(sim.js(JS, at), float), 6), axis=0)
        for det in ("inlens", "bse"):
            wd = 0.03; pixn = 0.005
            mag = 0.127 / (pixn * 1e-6 * 1024)
            sim.set(tilt=0.0, rot=0.0, srot=0.0, bsX=0.0, bsY=0.0, stageX=-at[0] * 1e-6, stageY=-at[2] * 1e-6, wd=wd, focus=wd - 82.3e-6, spot=1, detector=det,
                    hv=2000.0, dwell=1e-4, contrast=22.0, brightness=-4.0, res="1024x768", mag=mag, stigX=0.0, stigY=0.0)
            sim.wait(0.3)
            img = np.asarray(frame(sim)).astype(np.float32)
            pix = pixn * ph.field_scale(wd, wd - 82.3e-6)
            H, W = img.shape
            R = 110
            w = img[H // 2 - R:H // 2 + R, W // 2 - R:W // 2 + R]
            lo, hi = np.percentile(w, [0.5, 99.8])
            t = (np.clip((w - lo) / max(hi - lo, 1), 0, 1) * 255).astype(np.uint8)
            k = 3
            t = np.array(Image.fromarray(t).resize((2 * R * k, 2 * R * k), Image.NEAREST).convert("RGB"))
            hull = ConvexHull(P[:, [0, 2]]); poly = P[hull.vertices][:, [0, 2]]
            for a, b in zip(poly, np.roll(poly, -1, axis=0)):
                for s in np.linspace(0, 1, 200):
                    q = a + s * (b - a)
                    u = (q[0] - at[0]) / pix + (W / 2 - 0.5) - (W // 2 - R); v = (q[1] - at[2]) / pix + (H / 2 - 0.5) - (H // 2 - R)
                    cc, rr = int(round((u + 0.5) * k)), int(round((v + 0.5) * k))
                    if 0 <= rr < t.shape[0] and 0 <= cc < t.shape[1]: t[rr, cc] = (255, 0, 0)
            c0 = int(round((R - 0.5 + 0.5) * k))
            t[c0, c0 - 9:c0 + 10] = (0, 255, 0); t[c0 - 9:c0 + 10, c0] = (0, 255, 0)
            tiles.append(t)
            # the visible outline's centroid at 30 % of the peak
            from scipy import ndimage as ndi
            ws = ndi.gaussian_filter(w - np.median(w, axis=1)[:, None], 1.5)
            m = ndi.binary_fill_holes(ws > 0.3 * ws.max()); lab, n = ndi.label(m)
            sel = lab == lab[R, R]
            yy, xx = np.nonzero(sel)
            print(seed, det, "outline centroid - truth [um]: %+.4f %+.4f" % ((xx.mean() - (R - 0.5)) * pix, (yy.mean() - (R - 0.5)) * pix), "d_eq %.3f" % (2 * np.sqrt(sel.sum() / np.pi) * pix),
                  "hull d %.3f" % (2 * np.sqrt(hull.volume / np.pi)), flush=True)
S = np.zeros((660 * 3, 660 * 4, 3), np.uint8)
for i, t in enumerate(tiles): S[(i // 4) * 660:(i // 4 + 1) * 660, (i % 4) * 660:(i % 4 + 1) * 660] = t
Image.fromarray(S).save(out)
