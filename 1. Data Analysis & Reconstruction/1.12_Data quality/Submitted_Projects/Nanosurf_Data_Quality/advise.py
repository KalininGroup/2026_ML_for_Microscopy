"""Turn the measurements into one plain instruction. Used by score.py, app.py and the demo page."""
import numpy as np, wear
USUAL = dict(Q=.010, blur=.032, tip_y=.55, tip_x=.27)      # scan-to-scan scatter of one probe, from the 40 real silicon scans (blur as a logarithm)

RULES = [("damaged lines", "Scan again", "Some lines jump. Check for loose particles, then rescan."),      # first: broken lines can also look like smoothing or a double tip
         ("smoothed", "Use the raw data", "This scan was smoothed, so Q is set near zero. Score the raw channels."), ("may be a copy", "Use the raw data", "The two passes are nearly identical. Check that both raw channels were loaded."),
         ("double tip", "Replace the tip", "Every bump appears twice: possible double tip."),
         ("interference", "Remove the stripes", "Regular stripes in the spectrum. Realign the laser or look for electrical noise."), ("same profile", "Rotate the sample", "Every line shows the same profile. Rotate the sample and rescan.")]

def single(r, first=None):
    """One scan. first: result of an earlier good scan with the same tip, needed to judge the tip and the feedback."""
    w = " ".join(r["warnings"])
    for key, do, why in RULES:
        if key in w: return dict(level="bad", do=do, why=why)
    if first:
        if all(r[k] < first[k] - 2 * USUAL[k] for k in ("tip_x", "tip_y")): return dict(level="bad", do="Replace the tip", why="Sharpness fell in both directions. Only the tip can do that.")
        if np.log(r["blur_nm"] / first["blur_nm"]) > .1: return dict(level="warn", do="Retune the feedback", why="The feedback is slower: %.0f nm of blur instead of %.0f nm. The tip is fine." % (r["blur_nm"], first["blur_nm"]))
    if r["Q"] >= .75: return dict(level="good", do="Keep scanning", why="Both passes agree and nothing looks suspicious.")
    return dict(level="warn" if r["Q"] >= .5 else "bad", do="Reduce the noise", why="The passes agree only partly. Scan slower or check for vibration.")

def series(rs):
    """Scans of one tip in time order. The first five are the reference."""
    if len(rs) < wear.NREF + 1: return dict(level="info", do="Add more scans", why="Load at least %d scans of one tip, in time order, to check for wear." % (wear.NREF + 1), at=None)
    v = {k: np.array([r[k] for r in rs], float) for k in ("tip_x", "tip_y", "blur_nm", "loop_misfit")}; c = {k: wear.cusum(v[k], USUAL[k]) > wear.LIMIT for k in ("tip_x", "tip_y")}
    tip = wear.first(c["tip_y"] & (c["tip_x"] | (v["loop_misfit"] > .08))); fb = wear.first(wear.changed(v["blur_nm"]))
    if tip is not None: return dict(level="bad", do="Replace the tip", why="Sharpness fell in both directions. First alarm at scan %d." % (tip + 1), at=tip + 1)
    if fb is not None: return dict(level="warn", do="Retune the feedback", why="The feedback blur changed, but the tip is still sharp. First alarm at scan %d." % (fb + 1), at=fb + 1)
    return dict(level="good", do="Keep scanning", why="No sign of tip wear or feedback drift.", at=None)
