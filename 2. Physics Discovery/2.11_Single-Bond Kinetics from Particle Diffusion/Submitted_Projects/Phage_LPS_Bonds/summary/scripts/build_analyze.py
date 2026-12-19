# -*- coding: utf-8 -*-
"""Builds and runs summary/02_analyze_your_movie.ipynb: give it a track file, get the bonds, the constants and a viewer.

    P1_DATOS=/path/to/public python3 summary/scripts/build_analyze.py

The notebook only calls the main solution (v6_hmm/hmm_v6.py, `procesar`) with the options of the submission. Its
first code cell holds every input; as committed it fits the example movie BWPU3Z, which takes about 2 minutes on
one core and doubles as the test of the notebook. `cells(input_cell)` returns the cells for another input cell,
so the same code can be tried on other files without editing the notebook."""
import os
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parents[1]
NOTEBOOK = HERE / "02_analyze_your_movie.ipynb"

INPUT_CELL = r'''
# ============================ INPUT: this is the only cell you need to edit ============================
INPUT = "$P1_DATOS/examples_bonds/tracks/BWPU3Z.parquet"   # a .parquet or .csv file, or a folder with several
                                                            # (environment $VARIABLES are expanded)
DT_S = 1.0               # seconds between frames.          None: computed from the column t_s, if the file has it
N_FRAMES = 3600          # frames of the whole movie.       None: last frame + 1, with a warning
N_SITES = 6              # binding sites N, 6 or 18.        None: fit with both and compare
LABEL_FRACTION = 0.1432  # share of particles with a label. None: 1, with a warning
CONDITION = "C12"        # "C01" to "C15", if known.        None: unknown
DIGESTS_LPS = None       # True or False, if known.         None: unknown
MAX_TRACKS = None        # e.g. 60: quick try with part of the tracks. None: all of them
PROCESSES = 2            # fits that run at the same time (several files, or the two values of N)
OUTPUT_DIR = "../salidas/new_movie"                         # results go here, one subfolder per configuration
'''


def cells(input_cell=INPUT_CELL):
    C = []
    md = lambda t: C.append(nbf.v4.new_markdown_cell(t.strip("\n")))
    co = lambda t: C.append(nbf.v4.new_code_cell(t.strip("\n")))

    md(r"""
# Our model on your movie: from a track file to bonds and constants

**Challenge 2.11 · ML for Microscopy Hackathon 3 · UMSS site, Cochabamba, Bolivia**

Give this notebook the tracks of a movie and it returns, with our main solution (v6):

- the **number of bonds at every position** of every track, as a CSV with `track_id, frame, bonds`;
- the **constants of the movie**, `kon`, `koff`, `kdig`, `D_anchor` and `N`, as a second CSV;
- four plots: one track with its bonds, how many particles hold each number of bonds, the LPS that is left, and
  the diffusion law;
- the **viewer of v6**: the movie played with every particle coloured by its number of bonds.

You do not need to touch the code: **edit the first code cell and run everything**. If the file has a column
`bonds` with the true values, the notebook also reports the accuracy. That column is never given to the fit.

| Input | If you do not know it |
|---|---|
| columns `track_id, frame, x_um, y_um` (parquet or CSV; positions in µm) | they are required: the notebook stops with a clear message |
| `DT_S`, seconds between frames | required, unless the file has a column `t_s` |
| `N_FRAMES`, length of the movie in frames | last frame + 1, with a warning: it decides which tracks really end |
| `N_SITES`, 6 or 18 | both are fitted and compared, with a warning: they cannot always be told apart |
| `LABEL_FRACTION` | 1, with a warning: it only affects the measure of the LPS that is used up |
| `CONDITION`, or `DIGESTS_LPS` | 64 % of the losses are taken as digestion, and the notebook says that it is an assumption |

**Time.** On one core an example movie takes 2 to 5 minutes. Movies with 0.2 s per frame or `N = 18` can take more
than 15. `MAX_TRACKS` fits part of the tracks for a quick try. It needs `numpy` 2 or later, `scipy`, `pandas`,
`pyarrow`, `numba` and `matplotlib`.

As committed, the notebook fits the example movie `BWPU3Z` of the dataset
(doi:[10.5281/zenodo.24957323](https://doi.org/10.5281/zenodo.24957323)); set `P1_DATOS` to its `public/` folder to
run it as it is.

**What is trained, and what is fitted.** v6 is fitted to each movie by maximum likelihood, from its positions alone:
there are no network weights. What our training left in the repository, and this notebook uses, is: the options of
the submission (own rates for each particle, nine diffusion scales); the share of `kdig` in each condition
(`v6_hmm/resultados/por_condicion_v6.csv`); and, if `N` is not given, a comparison of the fits with 6 and 18 sites.

This notebook calls the code of the submission and explains little. `01_method.ipynb` tells how we built the model
and how good its answers are; the development record is in `summary/more/`.
""")
    co(input_cell)
    md(r"""
## 1. Set-up

Nothing to edit from here on.
""")
    co(r"""
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from matplotlib.ticker import PercentFormatter

assert int(np.__version__.split(".")[0]) >= 2, f"numpy 2 or later is needed (this is {np.__version__})"


def find_repository():
    # The folder that holds v6_hmm/, searched upwards from the working directory.
    for folder in [Path.cwd(), *Path.cwd().parents]:
        if (folder / "v6_hmm" / "hmm_v6.py").exists():
            return folder
    raise FileNotFoundError("run this notebook from inside the repository: v6_hmm/hmm_v6.py was not found")


REPO = find_repository()
sys.path.insert(0, str(REPO / "v6_hmm"))
import hmm_v6 as M                                   # the model of the main solution

BLUE, ORANGE, GREY = "#1a3fa0", "#f47230", "#8a8a8a"
plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.grid": True, "grid.alpha": .25,
                     "axes.spines.top": False, "axes.spines.right": False})
REQUIRED = ["track_id", "frame", "x_um", "y_um"]
DEFAULT_SHARE = 0.64                                  # share of kdig in koff + kdig, from the example movies
OUT = Path(OUTPUT_DIR)
notes = []                                            # everything that was assumed; shown at the end


def note(text):
    notes.append(text)
    print("NOTE:", text)


print("numpy", np.__version__, "| model:", Path(M.__file__).relative_to(REPO), "| results in:", OUT)
""")
    md(r"""
## 2. Read and check the tracks

Each row of a track file is one position of one particle. A file is read, checked and sorted, and a clean copy
with only the four columns of positions is written for the fit. A column `bonds`, if there is one, is kept apart
to score at the end.
""")
    co(r"""
def read_tracks(path):
    # One movie: checked, sorted by track and frame.
    if path.suffix.lower() not in (".parquet", ".csv"):
        raise ValueError(f"{path.name}: give a .parquet or a .csv file")
    table = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in table.columns]
    if missing:
        raise ValueError(f"{path.name}: column(s) {missing} not found. A track file needs {REQUIRED}; "
                         f"this one has {list(table.columns)}.")
    if table[REQUIRED].isna().any().any():
        raise ValueError(f"{path.name}: empty values in {REQUIRED}")
    if table.duplicated(["track_id", "frame"]).any():
        raise ValueError(f"{path.name}: a track has two positions in the same frame")
    if (table.frame < 0).any() or not np.allclose(table.frame, np.round(table.frame)):
        raise ValueError(f"{path.name}: `frame` must be a whole number, starting at 0")
    return table.sort_values(["track_id", "frame"], kind="stable").reset_index(drop=True)


def settings_of(name, table):
    # Frame interval, length of the movie and label fraction of one movie, from the input cell or from the file.
    if DT_S is not None:
        dt = float(DT_S)
    elif "t_s" in table.columns:
        steps = table.groupby("track_id")[["t_s", "frame"]].diff().dropna()
        dt = float(np.round((steps.t_s / steps.frame).median(), 6))
        note(f"{name}: DT_S not given; {dt:g} s between frames, computed from the column t_s.")
    else:
        raise ValueError(f"{name}: DT_S is needed, because the file has no column t_s")
    last = int(table.frame.max())
    if N_FRAMES is not None:
        n_frames = int(N_FRAMES)
        if n_frames <= last:
            raise ValueError(f"{name}: N_FRAMES = {n_frames}, but the file has a position at frame {last}")
    else:
        n_frames = last + 1
        note(f"{name}: N_FRAMES not given; taken as the last frame + 1 = {n_frames}. The length of the movie decides "
             "which tracks ended because the particle left, so give it if you know it.")
    if LABEL_FRACTION is not None:
        label_fraction = float(LABEL_FRACTION)
        assert 0 < label_fraction <= 1, "LABEL_FRACTION is a share between 0 and 1"
    else:
        label_fraction = 1.0
        note(f"{name}: LABEL_FRACTION not given; taken as 1 (every particle is tracked). It only affects how the LPS "
             "that is used up is measured.")
    return dt, n_frames, label_fraction


assert N_SITES in (None, 6, 18), "N_SITES is 6, 18 or None"
assert DIGESTS_LPS in (None, True, False)
source = Path(os.path.expandvars(str(INPUT))).expanduser()
if "$" in str(source):
    raise FileNotFoundError(f"an environment variable of INPUT is not set: {INPUT}")
if not source.exists():
    raise FileNotFoundError(f"INPUT not found: {INPUT}")
files = sorted(p for p in source.iterdir() if p.suffix.lower() in (".parquet", ".csv")) if source.is_dir() else [source]
if not files:
    raise FileNotFoundError(f"no .parquet or .csv file in {INPUT}")

movies, truth = {}, {}
for path in files:
    name = path.stem
    table = read_tracks(path)
    dt, n_frames, label_fraction = settings_of(name, table)
    tracks_in_file = table.track_id.nunique()
    if MAX_TRACKS is not None and tracks_in_file > MAX_TRACKS:
        keep = table.track_id.drop_duplicates().sample(int(MAX_TRACKS), random_state=0)
        table = table[table.track_id.isin(keep)].reset_index(drop=True)
        label_fraction *= MAX_TRACKS / tracks_in_file          # a smaller share of the particles is now seen
        note(f"{name}: quick try with {MAX_TRACKS} of {tracks_in_file} tracks. The constants are noisier, and the label "
             f"fraction is scaled to {label_fraction:.4f} so that the LPS used up still counts every particle.")
    if "bonds" in table.columns:
        truth[name] = table.bonds.to_numpy().astype(int)       # kept apart: only to score, at the end
    movies[name] = dict(table=table[REQUIRED], dt=dt, n_frames=n_frames, label_fraction=label_fraction,
                        candidates=[int(N_SITES)] if N_SITES else [6, 18])

overview = pd.DataFrame({name: dict(tracks=m["table"].track_id.nunique(), positions=len(m["table"]), dt_s=m["dt"],
                                    n_frames=m["n_frames"], label_fraction=round(m["label_fraction"], 4),
                                    N_to_fit=" and ".join(map(str, m["candidates"])), true_bonds_in_file=name in truth)
                         for name, m in movies.items()}).T
display(overview)
print(f"checks passed: {len(movies)} movie(s) with the columns {REQUIRED}, sorted, no repeated position")
""")
    md(r"""
## 3. Fit

One call to `procesar` per movie and per value of `N`, with **the options of our submission**: own rates for each
particle (`het=True`) and nine values of the diffusion scale (`n_d=9`). The defaults of `procesar` are different, so
both are always given. `previo=None` starts the fit from the data alone.

`procesar` returns a stored result without fitting again, so **each configuration gets its own folder**: changing any
input above leads to a new fit.
""")
    co(r"""
def folder_of(name, m, n_sites):
    # One folder per configuration: the name carries a fingerprint of everything that changes the fit.
    text = (f"{name}|N{n_sites}|dt{m['dt']:g}|T{m['n_frames']}|lf{m['label_fraction']:.6g}|"
            f"tracks{m['table'].track_id.nunique()}|rows{len(m['table'])}|het|9")
    return OUT / name / f"N{n_sites}_{hashlib.sha1(text.encode()).hexdigest()[:8]}"


tasks = []
for name, m in movies.items():
    for n_sites in m["candidates"]:
        folder = folder_of(name, m, n_sites)
        clean = folder / "input" / f"{name}.parquet"
        clean.parent.mkdir(parents=True, exist_ok=True)
        m["table"].to_parquet(clean, index=False)              # only positions: the fit cannot see any `bonds`
        stored = (folder / "params" / f"{name}.json").exists()
        tasks.append(dict(name=name, N=n_sites, folder=folder, clean=clean, stored=stored,
                          call=dict(ruta=str(clean), N=n_sites, dt=m["dt"], n_frames=m["n_frames"],
                                    label_fraction=m["label_fraction"], salida=str(folder), previo=None,
                                    movie_id=name, het=True, n_d=9)))

started = time.time()
if PROCESSES > 1 and len(tasks) > 1:
    with ProcessPoolExecutor(min(int(PROCESSES), len(tasks))) as pool:
        futures = [pool.submit(M.procesar, **t["call"]) for t in tasks]
        for t, future in zip(tasks, futures):
            t["fit"] = future.result()
else:
    for t in tasks:
        t["fit"] = M.procesar(**t["call"])
for t in tasks:
    f = t["fit"]
    assert f["het"] and f["escalas_D"] == 9
    print(f"{t['name']}, N = {t['N']}: {'read from the stored result' if t['stored'] else 'fitted'} "
          f"(the fit took {f['segundos']:.0f} s) -> {t['folder']}")
print(f"total {time.time() - started:.0f} s")
""")
    md(r"""
## 4. `N`, and the constants

If `N` was not given, the movie was fitted with 6 and with 18 sites and the one with the lower BIC is kept. **The
two cannot always be told apart**: where particles rarely hold more than a few bonds, the motion says little about
how many sites are free.

The fit gives `kon` at the start of the movie, `D_anchor` and the **sum** `koff + kdig`. The motion of a particle
cannot tell a bond that is released from one that is cut. The sum is split with a share:
`kdig = share · (koff + kdig)` and `koff = (1 − share) · (koff + kdig)`.
""")
    co(r"""
by_condition = pd.read_csv(REPO / "v6_hmm" / "resultados" / "por_condicion_v6.csv").set_index("cond").f_kdig_usada
if DIGESTS_LPS is False:
    share, share_from = 0.0, "you said that this phage does not digest LPS"
elif CONDITION is not None:
    assert CONDITION in by_condition.index, f"CONDITION must be one of {list(by_condition.index)}"
    share, share_from = float(by_condition[CONDITION]), f"the share of condition {CONDITION} in our submission"
else:
    share, share_from = DEFAULT_SHARE, "ASSUMED: 64 %, the share measured in the example movies"
    note("neither CONDITION nor DIGESTS_LPS was given: 64 % of the losses are taken as digestion (kdig). This is an "
         "assumption; if the phage does not digest LPS, set DIGESTS_LPS = False.")

results, rows = {}, []
for name, m in movies.items():
    mine = [t for t in tasks if t["name"] == name]
    bic = {t["N"]: t["fit"]["modelos"][t["fit"]["elegido"]]["BIC"] for t in mine}
    best = min(mine, key=lambda t: bic[t["N"]])
    if len(mine) > 1:
        other = next(t for t in mine if t is not best)
        note(f"{name}: N_SITES not given. N = {best['N']} fits better than N = {other['N']} (BIC lower by "
             f"{bic[other['N']] - bic[best['N']]:,.0f}). The two values cannot always be told apart.")
    fit = best["fit"]
    total = fit["S_M1"]                                        # the rates of the model with LPS loss, as in the submission
    results[name] = dict(best, bonds=pd.read_parquet(best["folder"] / "bonds" / f"{name}.parquet"))
    rows.append(dict(movie_id=name, kon=fit["kon_M1"], koff=(1 - share) * total, kdig=share * total,
                     D_anchor=fit["D_anchor"], n_binders=int(fit["N"]), koff_plus_kdig=total, kdig_share=share,
                     lps_left_at_end=fit["c_fin_M1"], lps_loss_detected=fit["elegido"] == "M1"))

constants = pd.DataFrame(rows).set_index("movie_id")
display(constants.style.format({c: "{:.4g}" for c in ("kon", "koff", "kdig", "D_anchor", "koff_plus_kdig")} |
                               {"kdig_share": "{:.2f}", "lps_left_at_end": "{:.1%}"}))
display(Markdown(f"**Read this before using `koff` and `kdig`.** Their sum, `koff_plus_kdig`, is measured. Their split is "
                 f"an **estimate**: the share of `kdig` is {share:.2f}, from {share_from}. `n_binders` is `N`."))
""")
    md(r"""
## 5. The files

Two CSV files per run, in `OUTPUT_DIR`: the bonds of each movie, and one table with the constants of all the
movies. The columns of both are those of the challenge's submission.
""")
    co(r"""
OUT.mkdir(parents=True, exist_ok=True)
for name, r in results.items():
    answer = r["bonds"][["track_id", "frame"]].assign(bonds=r["bonds"].mediana.astype(int))
    assert len(answer) == len(movies[name]["table"]) and answer.bonds.between(1, r["N"]).all()
    answer.to_csv(OUT / f"{name}_bonds.csv", index=False)
    print(f"{OUT / (name + '_bonds.csv')}: {len(answer):,} rows (track_id, frame, bonds)")
constants.to_csv(OUT / "constants.csv", float_format="%.6g")
print(f"{OUT / 'constants.csv'}: {len(constants)} row(s) (movie_id, kon, koff, kdig, D_anchor, n_binders, and how the split was made)")
display(answer.head(4))
""")
    md(r"""
## 6. The plots

For each movie: **one track with its bonds**; **how many particles hold each number of bonds** during the movie;
**the LPS that is left**; and **the diffusion law**, the diffusion measured at each number of decoded bonds against
the law of the fit, `1/D(k) = k/D_anchor + c`.
""")
    co(r"""
def report(name):
    r, m = results[name], movies[name]
    fit, table, n_sites, dt = r["fit"], m["table"], r["N"], m["dt"]
    k = r["bonds"].mediana.to_numpy().astype(int)
    track_id, frame = table.track_id.to_numpy(), table.frame.to_numpy()
    step_um = np.r_[np.hypot(np.diff(table.x_um), np.diff(table.y_um)), np.nan]
    step_um[np.r_[track_id[1:] != track_id[:-1], True]] = np.nan          # the last position of a track has no step
    top = int(max(k.max(), truth[name].max() if name in truth else 0))
    colours = plt.cm.viridis_r(np.linspace(.08, 1, max(top, 2)))

    # one track: of those with 150 to 800 positions, the one whose bonds span the widest range
    per_track = pd.DataFrame({"track_id": track_id, "k": k}).groupby("track_id").k.agg(["size", "min", "max"])
    wanted = per_track[per_track["size"].between(150, 800)]
    wanted = wanted if len(wanted) else per_track
    chosen = (wanted["max"] - wanted["min"] + wanted["size"] / 1e6).idxmax()
    sel = track_id == chosen
    t_track = frame[sel] * dt
    fig, ax = plt.subplots(2, 1, figsize=(10, 4.4), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.3], hspace=.42))
    ax[0].plot(t_track, step_um[sel], lw=.7, color=GREY)
    ax[0].plot(t_track, pd.Series(step_um[sel]).rolling(25, center=True, min_periods=5).mean(), lw=2, color="black")
    ax[0].set(ylabel="step (µm)", title=f"{name}, track {chosen}: what the model sees")
    if name in truth:
        ax[1].step(t_track, truth[name][sel], where="post", lw=2.4, color=ORANGE, label="true bonds (never used in the fit)")
    ax[1].step(t_track, k[sel], where="post", lw=1.5, color=BLUE, label="bonds from the fit")
    ax[1].set(xlabel="time (s)", ylabel="bonds", ylim=(.5, top + 1.4), title="What it infers")
    ax[1].legend(frameon=False, ncol=2, fontsize=9, loc="upper left")
    plt.show()

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.7))
    # particles by number of bonds: mean number of tracked particles at each level, in 60 slices of the movie
    edges = np.linspace(0, m["n_frames"], 61)
    slice_of = np.clip(np.digitize(frame, edges) - 1, 0, 59)
    counts = np.zeros((top, 60))
    np.add.at(counts, (k - 1, slice_of), 1)
    counts /= np.diff(edges)
    minutes = (edges[:-1] + edges[1:]) / 2 * dt / 60
    ax[0].stackplot(minutes, counts, colors=colours, labels=[f"{i} bond{'s' * (i > 1)}" for i in range(1, top + 1)])
    ax[0].set(xlabel="time (min)", ylabel="tracked particles on the surface", title="Particles by number of bonds")
    ax[0].legend(frameon=False, fontsize=7, ncol=2 if top <= 8 else 3, loc="upper left")
    ax[0].margins(x=0)

    # LPS left: c(t) = 1 - (1 - c_fin) A(t)/A(T), with A(t) the bonds that all particles have held so far
    prepared = M.preparar(M.H.cargar(r["clean"]), m["n_frames"], dt)
    load = M.carga_enlaces(prepared, r["bonds"].kmed.to_numpy(), m["n_frames"], dt, m["label_fraction"])
    t_s = np.linspace(0, m["n_frames"] * dt, 200)
    ax[1].plot(t_s / 60, M.c_de_t(t_s, load, dt, fit["c_fin_M1"]), color=BLUE, lw=2)
    ax[1].set(xlabel="time (min)", ylabel="LPS left, relative to the start", ylim=(0, 1.05),
              title=f"LPS left: {fit['c_fin_M1']:.0%} at the end")
    ax[1].text(.04, .08, "loss of LPS detected (BIC)" if fit["elegido"] == "M1" else "loss of LPS not detected (BIC):\nwithin what the data allow, none",
               transform=ax[1].transAxes, fontsize=9)

    # diffusion law: one-frame steps whose decoded bonds do not change, against the law of the fit
    same = (track_id[1:] == track_id[:-1]) & (np.diff(frame) == 1) & (k[1:] == k[:-1])
    r2 = (np.diff(table.x_um) ** 2 + np.diff(table.y_um) ** 2)[same]
    by_k = pd.DataFrame({"k": k[:-1][same], "r2": r2}).groupby("k").r2.agg(["mean", "size"])
    by_k = by_k[by_k["size"] >= 200]
    measured = (by_k["mean"] - 2 * fit["off"]) / (4 * dt)
    k_axis = np.linspace(1, max(top, 2), 200)
    ax[2].plot(k_axis, 1 / (k_axis / fit["D_anchor"] + fit["c"]), color=BLUE, lw=2, label="law of the fit: 1/D = k/D_anchor + c")
    ax[2].plot(k_axis, fit["D_anchor"] / k_axis, ":", color=GREY, label="D_anchor / k")
    ax[2].plot(measured.index, measured, "o", color=ORANGE, ms=7, label="measured, by decoded bonds")
    ax[2].set(xlabel="bonds k", ylabel="D (µm²/s)", title=f"Diffusion law: D_anchor = {fit['D_anchor']:.3f} µm²/s")
    ax[2].legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.show()
    occupation = pd.Series(k).value_counts(normalize=True).sort_index()
    print(f"{name}: share of the positions at each number of bonds:", {int(i): f"{v:.1%}" for i, v in occupation.items()})
    gap = measured / (1 / (measured.index / fit["D_anchor"] + fit["c"])) - 1
    print(f"{name}: measured diffusion against the law of the fit, by decoded bonds:", {int(i): f"{v:+.0%}" for i, v in gap.items()})


for name in results:
    report(name)
""")
    md(r"""
**How to read the last panel.** The points use the bonds that the fit itself decoded, so they are not an
independent check of the law. They also lean away from it at both ends: positions are sorted into levels by how
fast they move, so the low levels keep the faster steps and the top level the slower ones. In the example movie
the points lie up to 11 % above the law at few bonds and 12 % below it at six bonds, while with the true bonds
the same law is within 1 % at every level (the check with true bonds is in `01_method.ipynb`, section 1.4). Levels that
hold few positions lean further. The line printed under the figure gives the gap at each level.
""")
    md(r"""
## 7. Watch it: the movie coloured by its bonds

The fit is handed to **the viewer of v6**: the particles move as in the experiment, and each one takes the colour
of its number of bonds. Press play or drag the time bar; click a particle to follow its track and its bonds in
time. If the file brought the true bonds, the buttons *Truth* and *Error* show them; the fit never read them.
The viewer is also written as a web page next to the CSV files, to open in any browser.

The viewer is a live page, and sites that show a saved notebook without running it (GitHub among them) leave it
blank. So a **still of the same view** is drawn first: one frame of the movie, each particle with the path of its
last minute, coloured by the bonds of the fit.
""")
    co(r"""
import html

VIEWER_POSITIONS = 60_000          # positions drawn in the viewer, so that the notebook stays light


class Frame:
    # A whole web page inside the notebook. It runs in the browser, so it also works in the saved notebook.
    def __init__(self, page, height, title):
        self.page, self.height, self.title = page, height, title

    def _repr_html_(self):
        return (f'<iframe srcdoc="{html.escape(self.page, quote=True)}" title="{self.title}" '
                f'style="width: 100%; height: {self.height}px; border: 0;">'
                "Interactive viewer: open this notebook in Jupyter or VS Code and trust it, or open the page "
                "written next to the CSV files.</iframe>")


def viewer_movie(name, max_positions=VIEWER_POSITIONS, seed=0):
    # The fit of one movie in the format of v6_hmm/visor/ (as v6_hmm/visor/exportar_visor.py writes it for the dataset).
    r, m = results[name], movies[name]
    params = json.loads((r["folder"] / "params" / f"{name}.json").read_text())
    table = m["table"].reset_index(drop=True)
    assert (r["bonds"].track_id.to_numpy() == table.track_id.to_numpy()).all()
    table = table.assign(k=r["bonds"].mediana.to_numpy().astype(int))
    if name in truth:
        table["kv"] = truth[name]
    scale = pd.read_parquet(r["folder"] / "escalas" / f"{name}.parquet").set_index("track_id").escala
    sizes = table.groupby("track_id").size()
    order = np.random.default_rng(seed).permutation(sizes.index.to_numpy())
    keep = np.sort(order[np.cumsum(sizes.loc[order].to_numpy()) <= max_positions]) if len(table) > max_positions else sizes.index.to_numpy()
    table = table[table.track_id.isin(keep)].reset_index(drop=True)
    model = params["modelos"]["M1" if "M1" in params["modelos"] else "M0"]["th"]
    answer = constants.loc[name]
    meta = dict(movie_id=name, nombre=name, conjunto=None, condicion=CONDITION, N=int(r["N"]), dt=float(m["dt"]),
                n_frames=int(m["n_frames"]), campo_um=100.0, label_fraction=float(m["label_fraction"]),
                trazas_total=int(len(sizes)), trazas=int(len(keep)), posiciones=int(len(table)),
                ajuste=dict(kon=float(model["kon"]), koff_kdig=float(model["S"]), D_anchor=float(params["D_anchor"]),
                            c=float(params["c"]), off=float(params["off"]), sigma_D=float(params["sigma_D"]),
                            c_fin=float(model["c_fin"]), A_T=float(params["A_T"]), elegido=params["elegido"],
                            kon_sin_agotamiento=float(params["kon_M0"]), BIC_M0=float(params["modelos"]["M0"]["BIC"]),
                            BIC_M1=float(params["modelos"].get("M1", params["modelos"]["M0"])["BIC"]),
                            D_anchor_enlaces=float(params["D_anchor"]), c_enlaces=float(params["c"]), off_enlaces=float(params["off"])),
                entrega={c: float(answer[c]) for c in ("kon", "koff", "kdig", "D_anchor")},
                fuente="v6, fitted in 02_analyze_your_movie.ipynb with the options of the submission")
    columns = dict(track=table.track_id.astype(int).tolist(), frame=table.frame.astype(int).tolist(),
                   x=np.round(table.x_um.to_numpy(), 3).tolist(), y=np.round(table.y_um.to_numpy(), 3).tolist(),
                   k=table.k.tolist())
    if "kv" in table:
        columns["kv"] = table.kv.astype(int).tolist()
    return dict(formato="visor-v6/1", meta=meta, columnas=columns,
                trazas=dict(track=[int(i) for i in keep], escala=[round(float(scale.get(i, 1.0)), 3) for i in keep]))


def still(movie, tail_s=60.0):
    # One frame of the viewer as a picture: where each particle is, the path of its last minute, and its bonds.
    meta, col = movie["meta"], pd.DataFrame(movie["columnas"])
    frame = int(col.groupby("frame").size().idxmax())            # the frame with most particles on the surface
    tail = col[(col.frame <= frame) & (col.frame > frame - tail_s / meta["dt"]) & col.track.isin(col.track[col.frame == frame])]
    levels = plt.get_cmap("viridis_r", meta["N"])
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    for _, path in tail.groupby("track"):
        ax.plot(path.x, path.y, lw=.7, color=GREY, alpha=.6, zorder=1)
    now = col[col.frame == frame]
    dots = ax.scatter(now.x, now.y, c=now.k, cmap=levels, vmin=.5, vmax=meta["N"] + .5, s=26, edgecolor="white", lw=.4, zorder=2)
    bar = fig.colorbar(dots, ax=ax, fraction=.046, pad=.02, ticks=range(1, meta["N"] + 1, 1 if meta["N"] <= 6 else 3))
    bar.set_label("bonds from the fit")
    ax.set(aspect="equal", xlabel="x (µm)", ylabel="y (µm)")
    ax.set_title(f"{meta['movie_id']}, minute {frame * meta['dt'] / 60:.0f}: {len(now)} particles on the surface\n"
                 f"(of the {meta['trazas']} tracks drawn in the viewer, out of {meta['trazas_total']})", fontsize=10)
    ax.grid(False)
    plt.show()


template = (REPO / "v6_hmm" / "visor" / "visor_plantilla.html").read_text(encoding="utf-8")
assert template.count("/*__DEMO__*/null") == 1
for name in results:
    movie = viewer_movie(name)
    still(movie)
    page = template.replace("/*__DEMO__*/null", json.dumps(movie, separators=(",", ":")).replace("</", "<\\/"))
    (OUT / f"{name}_viewer.html").write_text(page, encoding="utf-8")
    print(f"{name}: viewer with {movie['meta']['trazas']} of {movie['meta']['trazas_total']} tracks "
          f"({movie['meta']['posiciones']:,} positions) | also written to {OUT / (name + '_viewer.html')}")
    display(Frame(page, 1500, f"Viewer of v6: {name}"))
""")
    md(r"""
## 8. Accuracy, if the file brought the true bonds

Only now is the column `bonds` of the input used. The fit read a copy of the file without it.
""")
    co(r"""
if not truth:
    print("The input has no column `bonds`: there is nothing to score. The bonds above are estimates of the model.")
for name, true_k in truth.items():
    r = results[name]
    k = r["bonds"].mediana.to_numpy().astype(int)
    error = np.abs(k - true_k)
    print(f"{name}: {len(k):,} positions | exactly right {np.mean(error == 0):.1%} | within one bond {np.mean(error <= 1):.1%} "
          f"| mean absolute error {error.mean():.3f} | chance would give {1 / r['N']:.0%}")
    levels = range(1, r["N"] + 1) if r["N"] <= 6 else range(1, int(max(k.max(), true_k.max())) + 1)
    confusion = pd.crosstab(pd.Series(true_k, name="true"), pd.Series(k, name="decoded"), normalize="index")
    confusion = confusion.reindex(index=levels, columns=levels, fill_value=0.0)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw=dict(width_ratios=[1, 1.15]))
    ax[0].imshow(confusion.to_numpy(), cmap="Blues", vmin=0, vmax=1, origin="lower",
                 extent=(.5, len(levels) + .5, .5, len(levels) + .5))
    if len(levels) <= 8:
        for i in levels:
            for j in levels:
                v = confusion.loc[i, j]
                ax[0].text(j, i, f"{v:.0%}" if v >= .005 else "", ha="center", va="center", fontsize=8,
                           color="white" if v > .5 else "black")
    ax[0].set(xlabel="bonds from the fit", ylabel="true bonds", title=f"{name}: where the bonds go (rows add to 100 %)")
    ax[0].grid(False)
    exact = [np.mean(error[true_k == i] == 0) if (true_k == i).any() else np.nan for i in levels]
    near = [np.mean(error[true_k == i] <= 1) if (true_k == i).any() else np.nan for i in levels]
    ax[1].bar(list(levels), exact, color=BLUE, label="exact")
    ax[1].bar(list(levels), np.array(near) - np.array(exact), bottom=exact, color=BLUE, alpha=.25, label="off by one")
    ax[1].set(xlabel="true bonds", ylim=(0, 1.2), title="Accuracy by number of bonds")
    ax[1].yaxis.set_major_formatter(PercentFormatter(1))
    ax[1].legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    plt.tight_layout()
    plt.show()
""")
    md(r"""
## 9. What was assumed, and the test of this notebook

Every value that was not given, and what was put in its place:
""")
    co(r"""
for line in notes or ["Nothing: every input was given."]:
    print("-", line)
print(f"- koff and kdig: the share of kdig is {share:.2f} ({share_from}). Their sum is measured; the split is an estimate.")

# The test: the example movie BWPU3Z, with all its tracks and N = 6, has to give the values we checked.
if list(movies) == ["BWPU3Z"] and MAX_TRACKS is None and results["BWPU3Z"]["N"] == 6 and len(movies["BWPU3Z"]["table"]) == 398980:
    fit = results["BWPU3Z"]["fit"]
    expected = {"kon_M1": 0.0079, "S_M1": 0.0028, "D_anchor": 0.488}
    for key, value in expected.items():
        assert np.isclose(fit[key], value, rtol=0.05), (key, fit[key], value)
    exact = np.mean(results["BWPU3Z"]["bonds"].mediana.to_numpy() == truth["BWPU3Z"])
    assert 0.57 < exact < 0.61, exact
    print(f"\ntest passed: BWPU3Z gives kon, koff + kdig and D_anchor within 5 % of {expected}, and {exact:.1%} of its bonds exactly right")
""")
    md(r"""
**Other inputs.** This saved copy shows one case: a `.parquet` file with every input given. The script
`summary/scripts/check_analyze_paths.py` runs the same cells on a `.csv` copy of this movie, with 60 of its tracks
and with `N`, the frame time, the number of frames, the condition and the label fraction all left out, and checks
the answer row by row. That run chooses `N = 6`, the true value for this movie, and takes about five minutes on
two cores.
""")
    md(r"""
## Limits to keep in mind

- **`koff` and `kdig` separately are an estimate, not a measurement.** Their sum is measured. Use the sum whenever
  you can.
- **All the movies with answers have `N = 6` and one frame per second.** We could not measure the error of the
  model for `N = 18`, for other frame intervals or for high noise.
- **`N` is not always visible in the motion.** If you know it, give it.
- **Neighbouring numbers of bonds look alike**: between 5 and 6 bonds the diffusion changes by 17 %. Most errors
  are by one bond.
- The same file with other inputs gives another fit, in another folder. `OUTPUT_DIR` keeps them all.
""")
    return C


def tidy(path):
    # The code cells in the style of the repository: ruff format (ruff is in requirements-dev.txt). It changes how
    # the code is laid out, not what it does, and leaves the outputs as they are.
    import importlib.util
    import subprocess
    import sys

    if importlib.util.find_spec("ruff") is None:
        print("ruff is not installed: the code cells are left as they are written in this script")
        return
    subprocess.run([sys.executable, "-m", "ruff", "format", "--quiet", str(path)], check=True)


def build(input_cell=INPUT_CELL, out=NOTEBOOK, timeout=7200):
    from nbclient import NotebookClient

    nb = nbf.v4.new_notebook(cells=cells(input_cell))
    nb.metadata.kernelspec = dict(display_name="Python 3", language="python", name="python3")
    NotebookClient(nb, timeout=timeout, resources={"metadata": {"path": str(HERE)}}).execute()
    nbf.write(nb, out)
    tidy(out)
    return nb


if __name__ == "__main__":
    assert os.environ.get("P1_DATOS"), "set P1_DATOS to the public/ folder of the dataset (the example movie is read from it)"
    nb = build()
    print("written", NOTEBOOK.name, len(nb.cells), "cells")
