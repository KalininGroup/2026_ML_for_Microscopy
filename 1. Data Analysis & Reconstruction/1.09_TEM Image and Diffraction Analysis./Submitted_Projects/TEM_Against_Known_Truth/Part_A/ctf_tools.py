"""Shared helpers for Part A (CTF): loading cases, viewing images, running TEM-view's fitter and scoring.

    import ctf_tools as ct
    tem = ct.connect()                      # the simulator (only needed to run TEM-view's fitter or simulate)
    cases = ct.load_cases("test")           # our 200 test cases (with true answers), or "challenge" (the 60)
    ct.show_case("ctf-test-042")            # an image and its power spectrum, with the CTF zeros drawn on
    table = ct.score_cases(predictions)     # errors and official per-case scores against the test set's truth

Case names starting "ctf-test-" are ours (ctf_test_set/); the others ("ctf-000" ...) are the challenge's.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PART_A = os.path.dirname(os.path.abspath(__file__))     # this folder (Part_A/)
REPO = os.path.dirname(PART_A)                          # the repository, which holds the organisers' data
FOLDERS = {"challenge": os.path.join(REPO, "03-analysis-ground-truth", "data"),
           "test": os.path.join(PART_A, "ctf_test_set")}
TRUE_COLUMNS = {"defocus_nm": "true_defocus_nm", "astigmatism_nm": "true_astigmatism_nm",
                "astigmatism_deg": "true_astigmatism_deg"}
TRUE_COLOUR, FIT_COLOUR = "#00b894", "#f47230"   # rings drawn for the true and the fitted optics

sys.path.insert(0, os.path.join(REPO, "03-analysis-ground-truth"))
import score_analysis  # noqa: E402  (the organisers' scorer, used unchanged)


# ---------------------------------------------------------------- the simulator
def connect():
    """Start TEM-view (cloned next to this repo, with the hackathon kit) and return the microscope."""
    sys.path.insert(0, os.path.abspath(os.path.join(REPO, "..", "TEM-view-hackathon-2026", "kit")))
    sys.path.insert(1, os.path.abspath(os.path.join(REPO, "..", "kit")))
    os.environ.setdefault("TEMVIEW_ROOT", os.path.abspath(os.path.join(REPO, "..", "TEM-view")))
    for d in ("/opt/homebrew/bin", "/usr/local/bin"):  # let the kernel find Node.js
        if os.path.isdir(d) and d not in os.environ["PATH"].split(os.pathsep):
            os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
    import temview_kit as tk
    return tk.connect()


# ---------------------------------------------------------------- the data
def load_cases(which="test"):
    """The CTF cases of one set as a table: one row per case, with `path` to its image and, for the
    test set, the true answers as true_defocus_nm, true_astigmatism_nm and true_astigmatism_deg."""
    folder = FOLDERS[which]
    c = pd.read_csv(os.path.join(folder, "cases.csv"), dtype=str)
    c = c[c["part"] == "ctf"].reset_index(drop=True)
    c["path"] = [os.path.join(folder, f) for f in c["file"]]
    for k in ("kV", "Cs_mm", "pixel_A"):
        c[k] = c[k].astype(float)
    truth = os.path.join(folder, "TRUTH.csv")
    if os.path.exists(truth):
        c = c.merge(pd.read_csv(truth).rename(columns=TRUE_COLUMNS), on="case", how="left")
    return c


DRIVE_PART_A = os.path.join("Shared drives", "ML_For_Microscopy_Hackathon", "Sheffield-Younguns-1-09", "Part A")


def training_set_folder():
    """The ML training set's folder on the team's shared Google Drive (Part A/ctf_training_set), found through
    Google Drive for desktop on whichever account is signed in on this computer."""
    import glob
    found = glob.glob(os.path.join(os.path.expanduser("~/Library/CloudStorage"), "GoogleDrive-*", DRIVE_PART_A))
    if not found:
        raise FileNotFoundError("the shared drive's 'Part A' folder was not found: is Google Drive for desktop "
                                "running and signed in with an account that can see ML_For_Microscopy_Hackathon?")
    return os.path.join(found[0], "ctf_training_set")


def load_training_set(folder=None):
    """The training set as (labels, images): labels is a table with one row per image (true defocus_nm,
    astigmatism_nm, astigmatism_deg, and split = "train" or "validation"); images is an (N, 224, 224) float16
    array of NOISE-FREE images in the same order. Add noise with add_shot_noise when training."""
    folder = folder or training_set_folder()
    labels = pd.read_csv(os.path.join(folder, "labels.csv")).sort_values(["shard", "row_in_shard"], ignore_index=True)
    images = np.concatenate([np.load(os.path.join(folder, f"images_{s:03d}.npy")) for s in sorted(labels["shard"].unique())])
    assert len(images) == len(labels), "images and labels do not match: re-run the training-set notebook"
    return labels, images


def get_case(case):
    """One case's row from load_cases, found by name in whichever set it belongs to."""
    which = "test" if case.startswith("ctf-test-") else "challenge"
    hit = load_cases(which).query("case == @case")
    if hit.empty:
        raise KeyError(f"no CTF case called {case!r} in the {which} set")
    return hit.iloc[0]


def load_image(case):
    return np.load(get_case(case)["path"])["image"]


# ---------------------------------------------------------------- physics
def wavelength_A(kV):
    """Relativistic electron wavelength in Å (0.02508 Å at 200 kV)."""
    V = kV * 1e3
    return 12.2643 / np.sqrt(V * (1 + 0.978476e-6 * V))


def add_shot_noise(img, counts_per_px, rng):
    """Electron shot noise, made the same way as the challenge's noisy images: scale the noise-free image to a mean
    of counts_per_px and draw Poisson counts. counts_per_px=None returns the noise-free image unchanged.
    rng is a numpy random generator, e.g. np.random.default_rng(0)."""
    img = np.asarray(img, dtype=np.float64)
    if counts_per_px is None:
        return img.astype(np.float32)
    return rng.poisson(counts_per_px * img / img.mean()).astype(np.float32)


def power_spectrum(img):
    """log(1 + |FFT|) of the image with its mean removed, zero frequency at the centre (as in the starter)."""
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(img - img.mean()))))


def frequency_grid(n, pixel_A):
    """|k| (Å⁻¹) and its direction θ (radians) for each pixel of an n×n fftshift-ed power spectrum.
    θ is measured from +x (columns) towards +y (rows, i.e. downwards as imshow displays it)."""
    f = np.fft.fftshift(np.fft.fftfreq(n, d=pixel_A))
    kx, ky = np.meshgrid(f, f)
    return np.hypot(kx, ky), np.arctan2(ky, kx)


def ctf_phase(n, pixel_A, kV, Cs_mm, defocus_nm, astigmatism_nm=0.0, astigmatism_deg=0.0):
    """The aberration phase χ(k) in radians on an n×n fftshift-ed grid; the CTF is −sin χ.

    Convention (checked against noise-free simulations, see 03B): the defocus along direction θ is
    defocus + A1·cos 2(θ − θ_A), with A1 = astigmatism_nm (the full amplitude, not half of it),
    θ_A = astigmatism_deg, and negative defocus = underfocus. χ = π λ Δf k² + ½ π Cs λ³ k⁴.
    The CTF zeros, the dark Thon rings, are where χ is a whole multiple of π."""
    k, theta = frequency_grid(n, pixel_A)
    lam = wavelength_A(kV)
    df_A = 10 * (defocus_nm + astigmatism_nm * np.cos(2 * (theta - np.radians(astigmatism_deg))))
    return np.pi * lam * df_A * k ** 2 + 0.5 * np.pi * (Cs_mm * 1e7) * lam ** 3 * k ** 4


# ---------------------------------------------------------------- viewing
def _gray(ax, a, title=""):
    lo, hi = np.percentile(a, [0.5, 99.5])
    ax.imshow(a, cmap="gray", vmin=lo, vmax=hi)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def _optics(p):
    return (f"defocus {float(p['defocus_nm']):.1f} nm, "
            f"astig. {float(p['astigmatism_nm']):.1f} nm at {float(p['astigmatism_deg']):.0f}°")


def show_case(case, fit=None, rings=True, size=4.5):
    """Show one case: the image, and its power spectrum with the predicted CTF zeros drawn on it.

    case  -- a name such as "ctf-test-042" (our test set) or "ctf-000" (challenge set).
    fit   -- optional fitted values: a dict or table row with defocus_nm, astigmatism_nm, astigmatism_deg.
    rings -- draw the zeros: the true optics (test cases only) on the left half of the power spectrum,
             the fit on the right half. The spectrum is symmetric, so each half shows all the rings, and a
             good fit lines up with the dark rings just as the truth does."""
    c = get_case(case)
    img = np.load(c["path"])["image"]
    n = img.shape[0]
    has_truth = "true_defocus_nm" in c and pd.notna(c.get("true_defocus_nm"))
    truth = {k: c[v] for k, v in TRUE_COLUMNS.items()} if has_truth else None

    fig, ax = plt.subplots(1, 2, figsize=(2 * size, size + 0.6))
    _gray(ax[0], img, f"{case}   dose: {c['counts_per_px']} e⁻/px")
    _gray(ax[1], power_spectrum(img), "power spectrum")

    lines = []
    if truth is not None:
        lines.append(("true: " + _optics(truth), TRUE_COLOUR))
    if fit is not None:
        text = "fit:   " + _optics(fit)
        if truth is not None:
            s = score_analysis.case_score({k: str(fit[k]) for k in TRUE_COLUMNS},
                                          {k: str(v) for k, v in truth.items()})
            text += f"   (case score {s:.0f})"
        lines.append((text, FIT_COLOUR))

    if rings:
        k, _ = frequency_grid(n, c["pixel_A"])
        cols = np.arange(n)[None, :].repeat(n, 0)
        inside = (k > 0.02) & (k < 0.5 / c["pixel_A"])        # skip the centre; stop at Nyquist
        for p, half, colour in ((truth, cols < n // 2, TRUE_COLOUR), (fit, cols >= n // 2, FIT_COLOUR)):
            if p is None:
                continue
            chi = ctf_phase(n, c["pixel_A"], c["kV"], c["Cs_mm"],
                            float(p["defocus_nm"]), float(p["astigmatism_nm"]), float(p["astigmatism_deg"])) / np.pi
            chi = np.ma.masked_where(~(inside & half), chi)
            levels = np.arange(np.floor(chi.min()), np.ceil(chi.max()) + 1)
            ax[1].contour(chi, levels=levels, colors=colour, linewidths=0.7, alpha=0.9)

    for i, (text, colour) in enumerate(lines):
        fig.text(0.02, 0.06 - 0.04 * i, "■ ", color=colour, fontsize=10, va="bottom")
        fig.text(0.04, 0.06 - 0.04 * i, text, fontsize=9, va="bottom")
    if rings and lines:
        fig.text(0.98, 0.02, "rings: truth on the left half, fit on the right half", fontsize=8,
                 ha="right", va="bottom", color="#666666")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.08 + 0.04 * len(lines), wspace=0.04)
    plt.show()


# ---------------------------------------------------------------- the reference fitter and scoring
def run_reference(tem, cases):
    """Run TEM-view's own CTF fitter (tem.fit_ctf_image) on every case of a load_cases table.
    The fitter's `score` (how well its model matches, 0-1) is renamed fit_quality, so it is not confused
    with the case score."""
    rows = []
    for c in cases.itertuples():
        r = tem.fit_ctf_image(np.load(c.path)["image"], c.pixel_A, c.kV, c.Cs_mm)
        rows.append({"case": c.case, "defocus_nm": r["defocus_nm"], "astigmatism_nm": r["astigmatism_nm"],
                     "astigmatism_deg": r["astigmatism_deg"], "fit_resolution_A": r["fit_resolution_A"],
                     "fit_quality": r["score"]})
    return pd.DataFrame(rows)


def score_cases(predictions, which="test"):
    """Score predictions case by case against the true answers.

    predictions -- a table (or list of dicts) with case, defocus_nm, astigmatism_nm, astigmatism_deg;
                   any other columns (e.g. fit_quality) are kept. Only the cases it contains are scored,
                   so a subset can be scored on its own (the official scorer counts missing cases as 0).
    Returns one row per case with the truth, the prediction, the errors (err_*), the official case score
    (score_analysis.case_score, 0-100) and its three factors (f_defocus × f_astigmatism × f_angle × 100),
    which show what cost the points."""
    pred = pd.DataFrame(predictions)
    d = load_cases(which).merge(pred, on="case", how="inner")   # only the cases you give are scored
    d["score"] = [0.0 if pd.isna(r.defocus_nm) else score_analysis.case_score(
                      {k: str(getattr(r, k)) for k in TRUE_COLUMNS},
                      {k: str(getattr(r, v)) for k, v in TRUE_COLUMNS.items()})
                  for r in d.itertuples()]
    d["err_defocus_nm"] = d["defocus_nm"] - d["true_defocus_nm"]
    d["err_astigmatism_nm"] = d["astigmatism_nm"] - d["true_astigmatism_nm"]
    d["err_angle_deg"] = (d["astigmatism_deg"] - d["true_astigmatism_deg"] + 90) % 180 - 90
    g = lambda e, t: np.exp(-(e / t) ** 2)                        # same formula as score_analysis.py
    w = np.minimum(1, d["true_astigmatism_nm"] / 3)              # the axis matters less below 3 nm
    d["f_defocus"] = g(d["err_defocus_nm"], 5)
    d["f_astigmatism"] = g(d["err_astigmatism_nm"], 3)
    d["f_angle"] = (1 - w) + w * g(d["err_angle_deg"], 10)
    return d
