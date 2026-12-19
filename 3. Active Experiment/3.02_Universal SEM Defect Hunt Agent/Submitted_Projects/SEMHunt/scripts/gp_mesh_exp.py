"""Where are the vertices of the gap particle's mesh, relative to the point the page reports as its position?"""
import sys, json
import numpy as np
from plab import PAGE, setup
from semhunt.pagesim.page import PageSim
JS = """(at) => {
  const out = [];
  const root = window.__scene || null;
  if (!root) return {err: 'no scene'};
  root.traverse(o => {
    const g = o.geometry; if (!g || !g.attributes || !g.attributes.position) return;
    const p = g.attributes.position.array;
    const m = o.matrixWorld.elements;
    for (let i = 0; i < p.length; i += 3) {
      const dx = p[i] - at[0], dz = p[i + 2] - at[2];
      if (Math.abs(dx) < 0.6 && Math.abs(dz) < 0.6 && p[i + 1] > 0.001 && p[i + 1] < 1.2) out.push([p[i], p[i + 1], p[i + 2]]);
    }
  });
  return {n: out.length, pts: out.slice(0, 6000)};
}"""
with PageSim(sys.argv[1] if len(sys.argv) > 1 else PAGE) as sim:
    for seed in range(801, 809):
        ch = setup(sim, "gap-particle", seed, dust=0.0)
        at = ch["truth"]["defects"][0]["at"]
        r = sim.js(JS, at)
        if "err" in r:
            print(r); break
        P = np.array(r["pts"], float)
        if len(P) == 0:
            print(seed, "no vertices"); continue
        u = np.unique(np.round(P, 5), axis=0)
        d = ch["truth"]["params"].get("gap_particle_d", 0) * 1e6
        g1 = ch["truth"]["params"].get("electrode_gap", 0) * 1e6
        print(seed, "n %d unique %d" % (len(P), len(u)), "d %.2f gap %.2f" % (d, g1), "mean-at %+.4f %+.4f" % (u[:, 0].mean() - at[0], u[:, 2].mean() - at[2]),
              "bbox center-at %+.4f %+.4f" % ((u[:, 0].min() + u[:, 0].max()) / 2 - at[0], (u[:, 2].min() + u[:, 2].max()) / 2 - at[2]),
              "extent %.3f %.3f %.3f" % tuple(u.max(0) - u.min(0)), "y %.3f..%.3f" % (u[:, 1].min(), u[:, 1].max()), flush=True)
