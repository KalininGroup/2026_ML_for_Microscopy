import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "c1p22"); from common import *
sets = {
 "fine": ["sem_se_15kV", "sem_se_7p5kV", "bsd_composition", "bsd_height_shape_from_shading", "afm_topography_trace_processed", "fire_stiffness_trace", "fire_adhesion_trace", "fire_topography_trace_processed"],
 "broad": ["sem_se_broad", "bsd_composition_broad", "bsd_height_broad", "afm_topography_trace", "fire_stiffness_trace", "fire_adhesion_trace"],
}
for nm, chans in sets.items():
    sub = "fine_area" if nm == "fine" else "broad_area"
    fig, ax = plt.subplots(2, 4, figsize=(20, 10))
    for a, c in zip(ax.ravel(), chans):
        pat = f"Polymer/**/{sub}/SEM_BSD_AFM/{c}.tif"
        p = glob.glob(ROOT + "**/" + sub + "/SEM_BSD_AFM/" + c + ".tif", recursive=True)[0]
        im = tf.imread(p).astype(float); j = json.load(open(p[:-4] + ".json"))
        lo, hi = np.nanpercentile(im, [1, 99]); a.imshow(im, cmap="gray", vmin=lo, vmax=hi); a.set_title(c); a.axis("off")
        print(nm, c, im.shape, "nan", int(np.isnan(im).sum()), "units", j.get("units"), region(j))
    plt.tight_layout(); plt.savefig(f"c1p22/polymer_{nm}.png", dpi=45)
