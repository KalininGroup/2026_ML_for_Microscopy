"""Did it really focus?  One question, two ways to answer it, and a third honest answer.

check()        tries gold edges first, then carbon film. If neither gives enough evidence it says "cannot tell".
check_photo()  one real microscope photograph: is there astigmatism, and how much?"""
import numpy as np
import edge_checker as edge, film_checker as film
EDGE_MISFIT_MAX, FILM_EVIDENCE_MIN, PHOTO_EVIDENCE_MIN = 0.30, 0.03, 0.05     # fixed on 15 Dec before the fresh test
FILM_OFFSET = -6.0                                                           # nm, the film sits slightly below the particle
def check(im1, im2, dx, nudge, lib, target=-60, tol=20, astig_max=20):
    """Two images from one microscope, taken before and after a focus nudge the operator made (nm)."""
    e = edge.measure([(im1, dx, 0), (im2, dx, nudge)], lib)
    if e and e["misfit"] <= EDGE_MISFIT_MAX: how, c, a, ev = "gold edges", e["defocus"], e["astig"], 1 - e["misfit"]; m = e
    else:
        m = film.measure_pair(im1, im2, dx, nudge); how, c, a, ev = "carbon film", m["defocus"] - FILM_OFFSET, m["astig"], m["evidence"]
        if ev < FILM_EVIDENCE_MIN: return dict(verdict="cannot tell", method=None, evidence=ev)
    ok = abs(c - target) <= tol and a <= astig_max
    return dict(verdict="in focus" if ok else "not in focus", method=how, defocus=c, a1x=m["a1x"], a1y=m["a1y"], astig=a, evidence=ev)
def looks_like_a_photo(im):
    """Diffraction patterns and mostly black pictures vary far more in overall brightness than a TEM photograph."""
    from scipy.ndimage import gaussian_filter
    s = gaussian_filter(np.asarray(im, float)[::8, ::8], 4); return s.std() / s.mean() < 0.35
def check_photo(im, dx, cs_mm=1.0, astig_max=20):
    if not looks_like_a_photo(im): return dict(verdict="cannot tell", evidence=0.0, why="this does not look like a TEM photograph (a diffraction pattern?)")
    m = film.survey(im, dx, cs_mm * 1e6)
    if m["evidence"] < PHOTO_EVIDENCE_MIN: return dict(verdict="cannot tell", evidence=m["evidence"])
    return dict(verdict="astigmatism found" if m["astig"] > astig_max else "no large astigmatism", **m)
