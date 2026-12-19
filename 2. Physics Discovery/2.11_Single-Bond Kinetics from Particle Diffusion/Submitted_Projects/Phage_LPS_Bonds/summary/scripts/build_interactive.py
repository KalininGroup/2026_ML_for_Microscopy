# -*- coding: utf-8 -*-
"""Builds and runs summary/more/05_interactive.ipynb: the two solutions, to explore by hand.

    P1_DATOS=/path/to/public python3 summary/scripts/build_interactive.py

The notebook puts in one place the interactive pieces of the project: the viewer of the main solution
(v6_hmm/visor/), the track explorer of the second solution (lps_depletion_hmm/src/bondkin/explorer.py) and
figures with menus and sliders over the tables of the repository. One example movie is fitted with v6 the first
time (about 4 minutes on one core); after that the stored fit is read."""
import os
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parents[1]
NOTEBOOK = HERE / "more" / "05_interactive.ipynb"

C = []
md = lambda t: C.append(nbf.v4.new_markdown_cell(t.strip("\n")))
co = lambda t: C.append(nbf.v4.new_code_cell(t.strip("\n")))

md(r"""
# The two solutions, to explore by hand

**Challenge 2.11 · ML for Microscopy Hackathon 3 · UMSS site, Cochabamba, Bolivia**

Notebooks 1 and 2 build the main solution and apply it to a test movie, `../01_method.ipynb` scores every model
we tried, and `../02_analyze_your_movie.ipynb` runs the model on a new file. This notebook is for **looking**: every figure
can be moved, filtered or played.

| Part | What you can do | Whose piece it is |
|---|---|---|
| 1 | Play a movie with every particle coloured by its bonds | the viewer of the main solution, v6 |
| 2 | Follow one track and compare the true bonds with the answer of each solution | both solutions |
| 3 | Open a track and see how sure the model is at every position | the track explorer of the second solution |
| 4 | Point at any of the 150 submitted movies and compare the two solutions | both solutions |
| 5 | Choose a score and rank every model we tried | all models |
| 6 | Move the sliders of the physics: the diffusion law, and how many steps a decision needs | the model |
| 7 | Choose any of the 150 movies and any of its tracks (needs a running kernel) | both solutions |

**How to open it.** The figures are web pages inside the notebook, so they need a front end that runs them:
Jupyter, JupyterLab or VS Code, with the notebook **trusted**. The preview of GitHub shows the text and the
tables, not the figures. Part 1 works offline. Parts 2 to 6 load `plotly.js` from its CDN, so they need an
internet connection, and they keep working in the saved notebook without running anything. Part 7 needs a
running kernel.

All the numbers are from real movies of the dataset
(doi:[10.5281/zenodo.24957323](https://doi.org/10.5281/zenodo.24957323)), except in Part 6, which is a
calculation with the model and says so.
""")

co(r"""
MOVIE = "8PXAOX"        # the movie of Parts 1 to 3: one of the three with true bonds (8PXAOX, 9HV39E, BWPU3Z)
VIEWER_TRACKS = 100     # tracks drawn in the viewer of Part 1; all of them would make the notebook heavy
""")

co(r"""
import html
import json
import os
import re
import sys
import zipfile
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from IPython.display import display
from plotly.subplots import make_subplots
from scipy.stats import gamma as gamma_distribution


def find_repository():
    for folder in [Path.cwd(), *Path.cwd().parents]:
        if (folder / "v6_hmm" / "hmm_v6.py").exists():
            return folder
    raise FileNotFoundError("run this notebook from inside the repository: v6_hmm/hmm_v6.py was not found")


REPO = find_repository()
V6_DIR, SECOND_DIR, TABLES = REPO / "v6_hmm", REPO / "lps_depletion_hmm", REPO / "summary" / "data"
DATA = Path(os.environ.get("P1_DATOS", ""))
assert (DATA / "examples_bonds" / "movies.csv").exists(), "set P1_DATOS to the public/ folder of the dataset"
os.environ.setdefault("BONDKIN_DATA", str(DATA.resolve()))
sys.path[:0] = [str(V6_DIR), str(V6_DIR / "visor"), str(SECOND_DIR / "src")]

import hmm_v6 as M                                   # main solution: the model
import exportar_visor                                # main solution: the exporter of its viewer
from bondkin import explorer as second_explorer      # second solution: its track explorer

BLUE, ORANGE, GREY = "#1a3fa0", "#f47230", "#8a8a8a"
BOND_COLOURS = ["#c5e021", "#6ccd5a", "#27ad81", "#21908d", "#355f8d", "#472a7a"]      # 1 to 6 bonds, light to dark
FALLBACK = "Interactive figure: open the notebook in Jupyter or VS Code and trust it."


class Frame:
    # A whole web page inside the notebook. It runs in the browser, so it also works in the saved notebook.
    def __init__(self, page, height, title):
        self.page, self.height, self.title = page, height, title

    def _repr_html_(self):
        return (f'<iframe srcdoc="{html.escape(self.page, quote=True)}" title="{self.title}" '
                f'style="width: 100%; height: {self.height}px; border: 0;">{FALLBACK}</iframe>')


def show(fig, title="interactive figure"):
    # A plotly figure as a page of its own: no extension of the notebook is needed to draw it.
    fig.update_layout(template="plotly_white", font=dict(size=13), hoverlabel=dict(font_size=12))
    fig.update_layout(margin={side: fig.layout.margin[side] or size for side, size in dict(l=70, r=30, t=70, b=60).items()})
    page = fig.to_html(include_plotlyjs="cdn", full_html=True, config={"displaylogo": False, "responsive": True})
    display(Frame(page, int(fig.layout.height or 450) + 24, title))


print("repository found | dataset found | movie of Parts 1 to 3:", MOVIE)
""")

# ======================================================================================= Part 1
md(r"""
---
# Part 1. The main solution: a movie, coloured by its bonds

v6 is one physical hidden Markov model per movie. A single fit gives the bonds at every position and the
constants of the movie. Here the example movie is fitted with the options of our submission, and the result is
handed to **the viewer of v6**: the particles move as in the experiment and each one takes the colour of its
number of bonds. This movie has true bonds, which the fit never reads; the viewer uses them only to show where
the model is right.
""")
co(r"""
info = pd.read_csv(DATA / "examples_bonds" / "movies.csv").set_index("movie_id").loc[MOVIE]
conditions = pd.read_csv(DATA / "conditions.csv").set_index("condition_id")
N_SITES, DT = int(conditions.loc[info.condition_id, "max_multivalency"]), float(info.dt_s)

FITS = REPO / "salidas" / "interactive"       # same layout as v6_hmm/correr_v6.py: <set>/params, bonds, escalas
fit = M.procesar(str(DATA / "examples_bonds" / "tracks" / f"{MOVIE}.parquet"), N=N_SITES, dt=DT,
                 n_frames=int(info.n_frames), label_fraction=float(info.label_fraction),
                 salida=str(FITS / "examples_bonds"), previo=None, het=True, n_d=9)

tracks = pd.read_parquet(DATA / "examples_bonds" / "tracks" / f"{MOVIE}.parquet")
tracks = tracks.sort_values(["track_id", "frame"], kind="stable").reset_index(drop=True)
decoded = pd.read_parquet(FITS / "examples_bonds" / "bonds" / f"{MOVIE}.parquet")
assert (decoded.track_id.values == tracks.track_id.values).all() and (decoded.frame.values == tracks.frame.values).all()
tracks["v6"] = decoded.mediana.to_numpy().astype(int)
error = (tracks.v6 - tracks.bonds).abs()
print(f"{MOVIE} ({info.condition_id}, N = {N_SITES}, dt = {DT:g} s): {tracks.track_id.nunique()} tracks, {len(tracks):,} positions | "
      f"the fit took {fit['segundos']:.0f} s")
print(f"v6: kon at the start {fit['kon_M1']:.4f} 1/s | koff + kdig {fit['S_M1']:.4f} 1/s | D_anchor {fit['D_anchor']:.3f} µm²/s | "
      f"LPS left at the end {fit['c_fin_M1']:.0%} (loss {'detected' if fit['elegido'] == 'M1' else 'not detected'} by BIC)")
print(f"v6 against the true bonds, all positions: exactly right {np.mean(error == 0):.1%} | within one bond {np.mean(error <= 1):.1%}")
""")
md(r"""
**How to use the viewer.** Press play, or drag the time bar. Click a particle to follow it: its track, its bonds
in time and the true bonds appear in the panels. Scroll inside the frame to reach the panels below the field. The tiles give the constants of the fit and the share of
positions that are exactly right. The page can also load other movies exported with
`v6_hmm/visor/exportar_visor.py`, and a file of bonds from another model to compare it with v6.
""")
co(r"""
exportar_visor.DATOS = DATA
movie_for_viewer = exportar_visor.exportar(MOVIE, FITS, FITS, VIEWER_TRACKS)
for axis in ("x", "y"):                               # positions to the nanometre: a third of the size, same picture
    movie_for_viewer["columnas"][axis] = [round(float(v), 3) for v in movie_for_viewer["columnas"][axis]]
page = (V6_DIR / "visor" / "visor_plantilla.html").read_text(encoding="utf-8")
assert page.count("/*__DEMO__*/null") == 1
page = page.replace("/*__DEMO__*/null", json.dumps(movie_for_viewer, separators=(",", ":")).replace("</", "<\\/"))
print(f"viewer of v6 with {movie_for_viewer['meta']['trazas']} of the {movie_for_viewer['meta']['trazas_total']} tracks of {MOVIE} "
      f"({movie_for_viewer['meta']['posiciones']:,} positions). The whole viewer is in v6_hmm/visor/visor_v6.html.")
display(Frame(page, 1500, "Viewer of v6"))
""")

# ======================================================================================= Part 2
md(r"""
---
# Part 2. One track, three readings: the truth, v6 and the second solution

The second solution is also a physical HMM with LPS depletion, written apart from v6, with its own code and its
own choices. Here both answer the same tracks. The tracks are the ones that the explorer of the second solution
stores for this movie (Part 3), so its answer is read from there, and the answer of v6 comes from the fit of
Part 1.

**Choose a track in the menu.** Top: the length of each step, which is all that the models see. Bottom: the true
bonds as a wide grey band, v6 in blue and the second solution in orange. The two lines are drawn slightly above
and below the level so that both stay visible when they agree. Drag to zoom, double click to go back.
""")
co(r"""
stored_page = (SECOND_DIR / "docs" / "explorer.html").read_text(encoding="utf-8")
start = stored_page.index("const DATA = ") + len("const DATA = ")
stored, _ = json.JSONDecoder().raw_decode(stored_page[start:])       # what the explorer page of the second solution shows
second_movies = sorted(stored["movies"], key=lambda m: m["id"] != MOVIE)
second_movie = second_movies[0]
assert second_movie["id"] == MOVIE, f"{MOVIE} is not in the explorer of the second solution"

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.34, .66], vertical_spacing=.07)
rows, labels = [], []
for n, tr in enumerate(second_movie["tracks"]):
    track_id = int(re.match(r"track (\d+)", tr["label"]).group(1))
    frames = np.rint((tr["t0"] + np.array(tr["t"])) / DT).astype(int)
    mine = tracks[tracks.track_id == track_id].set_index("frame").reindex(frames)
    truth, second_k, v6_k = np.array(tr["truth"]), np.array(tr["k"]), mine.v6.to_numpy()
    assert mine.v6.notna().all() and (mine.bonds.to_numpy() == truth).all(), "the two solutions must hold the same positions"
    t, on = frames * DT, n == 0
    fig.add_scatter(x=t, y=tr["step"], mode="lines", line=dict(color=GREY, width=1), name="step (µm)", visible=on,
                    showlegend=False, hovertemplate="t = %{x:.0f} s<br>step %{y:.2f} µm<extra></extra>", row=1, col=1)
    fig.add_scatter(x=t, y=truth, mode="lines", line=dict(color="rgba(0,0,0,.22)", width=9, shape="hv"), name="true bonds",
                    visible=on, hovertemplate="true: %{y}<extra></extra>", row=2, col=1)
    fig.add_scatter(x=t, y=v6_k + .07, mode="lines", line=dict(color=BLUE, width=2, shape="hv"), name="v6 (main solution)",
                    visible=on, customdata=v6_k, hovertemplate="v6: %{customdata}<extra></extra>", row=2, col=1)
    fig.add_scatter(x=t, y=second_k - .07, mode="lines", line=dict(color=ORANGE, width=2, shape="hv"), name="second solution",
                    visible=on, customdata=second_k, hovertemplate="second: %{customdata}<extra></extra>", row=2, col=1)
    rows.append({"track": track_id, "positions": len(t), "v6 exactly right": np.mean(v6_k == truth),
                 "second exactly right": np.mean(second_k == truth), "both give the same": np.mean(v6_k == second_k)})
    labels.append(f"track {track_id}: {len(t)} positions, true bonds {truth.min()} to {truth.max()}")

n_tracks = len(labels)
fig.update_layout(height=560, hovermode="x unified", legend=dict(orientation="h", y=-.14),
                  title=dict(text=f"{MOVIE}: one track at a time", x=.01),
                  updatemenus=[dict(x=1, xanchor="right", y=1.17, buttons=[
                      dict(label=label, method="update", args=[{"visible": [i // 4 == n for i in range(4 * n_tracks)]}])
                      for n, label in enumerate(labels)])])
fig.update_yaxes(title_text="step (µm)", row=1, col=1)
fig.update_yaxes(title_text="bonds", dtick=1, range=[.5, N_SITES + .5], row=2, col=1)
fig.update_xaxes(title_text="time in the movie (s)", row=2, col=1)
show(fig, "One track, three readings")
display(pd.DataFrame(rows).set_index("track").style.format({c: "{:.0%}" for c in rows[0] if c not in ("track", "positions")}))
""")
md(r"""
Six tracks are enough to see how the two solutions behave, not to rank them: on one track either can be ahead.
The two answers move together, and both lag behind the truth when a bond forms or breaks, because a change of
level only shows after several steps. The comparison over every position of the three example movies is in
`../01_method.ipynb` (section 3.3): the two solutions give the same answer in 90 % of the positions.
""")

# ======================================================================================= Part 3
md(r"""
---
# Part 3. The second solution: how sure is the model at every position?

The **track explorer of the second solution** shows what a single number of bonds hides: the probability of
every number of bonds at every position. A dark, narrow band means that the model is sure; a wide, pale one
means that two or three levels explain the motion equally well. It also draws the LPS left in that movie, with
its interval, and the constants with theirs.

**How to use it.** Choose a movie and a track in the menus, then move the slider along the track: the marker
moves in the path, in the probabilities and in the LPS clock at the same time. The page holds eight movies, one
per kind of setting of the dataset: the three with true bonds, and five without, among them `N = 18` and frame
intervals of 0.2 s and 5 s.

The constants and intervals in its table come from the latest run of the second solution's own pipeline. The
answers that we submit for it are in `lps_depletion_hmm/v3c_submission/` and are the ones compared in Part 4:
the same model for the bonds, `kon`, the sum `koff + kdig` and `D_anchor`, and the rule of v1 for the split.
""")
co(r"""
display(second_explorer.Explorer(second_movies))
print("explorer of the second solution:", ", ".join(f"{m['id']} ({len(m['tracks'])} tracks)" for m in second_movies))
print("The standalone page is lps_depletion_hmm/docs/explorer.html.")
""")

# ======================================================================================= Part 4
md(r"""
---
# Part 4. The 150 submitted movies: v6 next to the second solution

Each point is one movie of our submission, 75 of `data/` and 75 of `test/`. No truth exists for them, so this is
not a score: it shows **where two models written apart give the same answer**, and where they do not.

**Choose a constant in the menu and point at a movie** to read its condition, its `N` and both values. Points on
the line are movies where the two solutions agree.
""")
co(r"""
def submitted(folder):
    return pd.concat([pd.read_csv(folder / f"params_{s}.csv").assign(set=s) for s in ("data", "test")]).set_index("movie_id")


v6, second = submitted(V6_DIR / "resultados"), submitted(SECOND_DIR / "v3c_submission" / "resultados")
agreement = pd.read_csv(TABLES / "solutions_agreement.csv").set_index("movie_id")
raw = pd.read_csv(V6_DIR / "resultados" / "estimaciones_crudas_v6.csv")
raw = raw[raw.conj.isin(["data", "test"])].set_index("movie_id")
assert len(v6) == len(second) == len(agreement) == len(raw) == 150 and set(v6.index) == set(second.index)
second = second.loc[v6.index]
for table in (v6, second):
    table["total"] = table.koff + table.kdig
condition = agreement.condition.reindex(v6.index).fillna("not given (test/)")

constants = {"kon": "kon at the start (1/s)", "total": "koff + kdig (1/s)", "D_anchor": "D_anchor (µm²/s)",
             "koff": "koff (1/s), an estimate", "kdig": "kdig (1/s), an estimate"}
fig, summary_rows = go.Figure(), []
for n, (key, label) in enumerate(constants.items()):
    ok = (v6[key] > 0) & (second[key] > 0)                      # a log axis cannot draw the movies answered with kdig = 0
    lo, hi = min(v6[key][ok].min(), second[key][ok].min()) * .85, max(v6[key][ok].max(), second[key][ok].max()) * 1.18
    fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="black", width=1), hoverinfo="skip",
                    showlegend=False, visible=n == 0)
    for set_name, colour in (("data", BLUE), ("test", ORANGE)):
        pick = ok & (v6.set == set_name)
        custom = np.c_[v6.index[pick], condition[pick], v6.n_binders[pick], v6[key][pick] / second[key][pick]]
        fig.add_scatter(x=second[key][pick], y=v6[key][pick], mode="markers", name=f"{set_name}/", visible=n == 0,
                        marker=dict(color=colour, size=8, opacity=.75, line=dict(color="white", width=.5)), customdata=custom,
                        hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]} · N = %{customdata[2]}<br>v6 %{y:.4g}<br>"
                                      "second %{x:.4g}<br>v6 / second = %{customdata[3]:.2f}<extra></extra>")
    gap = np.abs(np.log10(v6[key][ok] / second[key][ok]))
    summary_rows.append({"constant": label, "movies drawn": int(ok.sum()), "typical difference": 10 ** gap.median() - 1,
                         "largest difference": 10 ** gap.max() - 1, "movie of the largest": gap.idxmax()})
fig.update_layout(height=560, title=dict(text="150 movies: the same constant from the two solutions", x=.01),
                  legend=dict(orientation="h", y=-.16),
                  updatemenus=[dict(x=1, xanchor="right", y=1.15, buttons=[
                      dict(label=label, method="update",
                           args=[{"visible": [i // 3 == n for i in range(3 * len(constants))]},
                                 {"xaxis.title.text": f"second solution: {label}", "yaxis.title.text": f"v6: {label}",
                                  "xaxis.autorange": True, "yaxis.autorange": True}])
                      for n, label in enumerate(constants.values())])])
fig.update_xaxes(type="log", title_text=f"second solution: {constants['kon']}")
fig.update_yaxes(type="log", title_text=f"v6: {constants['kon']}")
show(fig, "The constants of the 150 movies")
display(pd.DataFrame(summary_rows).set_index("constant").style.format({"typical difference": "{:.1%}", "largest difference": "{:.0%}"}))
same_zero = int(((v6.kdig == 0) & (second.kdig == 0)).sum())
print(f"kdig = 0 in both solutions: {same_zero} movies (not drawn in the panels of koff and kdig) | "
      f"in only one of them: {int(((v6.kdig == 0) != (second.kdig == 0)).sum())}")
""")
md(r"""
`kon`, the sum `koff + kdig` and `D_anchor` are measured by each model on its own, and they agree closely: in a
typical movie they differ by 4 %, 3 % and 1 %. `koff` and `kdig` separately also differ by about 4 % in a typical
movie, but by up to 40 % in some. The reason is known: the motion gives only their sum, and each solution splits
it with its own rule, the second solution with the 64 % of the example movies and v6 with a share for each
condition. The split is an estimate in both.

Below, two more views of the same 150 movies. **Left, what v6 follows:** the LPS left at the end of each movie,
and how much larger `kon` at the start is than the `kon` of the whole movie. **Right, the bonds:** the share of
positions where both solutions give the same number, against how many bonds the particles of that movie hold.
""")
co(r"""
gain = raw.kon / raw.kon_M0                           # kon at the start over kon without LPS loss, both fitted by v6
detected = raw.elegido == "M1"
fig = make_subplots(rows=1, cols=2, horizontal_spacing=.1,
                    subplot_titles=("v6: what following the LPS changes", "Bonds: where the two solutions agree"))
for flag, colour, name in ((True, BLUE, "LPS loss detected by BIC"), (False, GREY, "LPS loss not detected")):
    pick = detected == flag
    fig.add_scatter(x=raw.c_fin_M1[pick], y=gain[pick], mode="markers", name=name, legendgroup="lps",
                    marker=dict(color=colour, size=8, opacity=.8), customdata=np.c_[raw.index[pick], raw.cond[pick].fillna("not given (test/)")],
                    hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>LPS left %{x:.0%}<br>kon at the start is "
                                  "%{y:.2f} times the kon of the whole movie<extra></extra>", row=1, col=1)
for n_sites, colour in ((6, BLUE), (18, ORANGE)):
    pick = agreement.N_v6 == n_sites
    fig.add_scatter(x=agreement.mean_bonds_v6[pick], y=agreement.agree[pick], mode="markers", name=f"N = {n_sites}",
                    legendgroup="bonds", marker=dict(color=colour, size=8, opacity=.8, symbol="diamond"),
                    customdata=np.c_[agreement.index[pick], agreement.condition[pick].fillna("not given (test/)"),
                                     agreement.within_1[pick], agreement.positions[pick]],
                    hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>same bonds in %{y:.1%} of %{customdata[3]:,} positions"
                                  "<br>within one bond in %{customdata[2]:.1%}<br>mean bonds (v6) %{x:.2f}<extra></extra>", row=1, col=2)
fig.update_xaxes(title_text="LPS left at the end of the movie", tickformat=".0%", row=1, col=1)
fig.update_yaxes(title_text="kon at the start / kon of the whole movie", row=1, col=1)
fig.update_xaxes(title_text="mean number of bonds in the movie (v6)", row=1, col=2)
fig.update_yaxes(title_text="positions with the same bonds", tickformat=".0%", row=1, col=2)
fig.update_layout(height=480, legend=dict(orientation="h", y=-.2))
show(fig, "LPS and bonds of the 150 movies")
weights = agreement.positions
print(f"LPS loss detected by v6 in {int(detected.sum())} of 150 movies | kon at the start over kon of the whole movie: "
      f"median {gain[detected].median():.2f} where detected, largest {gain.max():.1f} in {gain.idxmax()} ({raw.cond[gain.idxmax()]})")
print(f"same bonds in {np.average(agreement.agree, weights=weights):.1%} of the {int(weights.sum()):,} positions; within one bond in "
      f"{np.average(agreement.within_1, weights=weights):.2%} | N = 6: {np.average(agreement.agree[agreement.N_v6 == 6], weights=weights[agreement.N_v6 == 6]):.1%} "
      f"| N = 18: {np.average(agreement.agree[agreement.N_v6 == 18], weights=weights[agreement.N_v6 == 18]):.1%}")
""")
md(r"""
Where little LPS is left, `kon` at the start is several times the `kon` of the whole movie: a model without the
loss of LPS would answer the wrong `kon` exactly there. The two solutions follow that loss, each in its own way,
and that is why their `kon` agree.

The bonds agree less in the movies with `N = 18` and in those where the particles hold many bonds. Those are
the settings with no example movie, so we cannot say which of the two is closer to the truth there.
""")

# ======================================================================================= Part 5
md(r"""
---
# Part 5. Every model we tried

All the models, scored on the same example movies with the official `score.py`: three movies with true bonds for
the bonds, three with true constants for the constants. **Choose a score in the menu.** The two solutions that
we submit are in colour.

For the constants, the score is the mean error in `|log10|`: 0.30 means a factor of 2.
""")
co(r"""
models = pd.read_csv(TABLES / "model_comparison.csv")
scores = {"bonds_exact": ("Bonds exactly right (higher is better)", ".1%"),
          "bonds_mae": ("Bonds: mean absolute error (lower is better)", ".3f"),
          "kon": ("kon: mean |log10| error (lower is better)", ".3f"),
          "koff": ("koff: mean |log10| error (lower is better)", ".3f"),
          "kdig": ("kdig: mean |log10| error (lower is better)", ".3f"),
          "D_anchor": ("D_anchor: mean |log10| error (lower is better)", ".3f")}
colour_of = lambda m: BLUE if m == "v6" else ORANGE if m == "v3c" else "#c2c6cf"
name_of = lambda r: "v6, main solution" if r.model == "v6" else "second solution" if r.model == "v3c" else r.label


def bars(key):
    # One score: the models that have it, the best at the top.
    sub = models.dropna(subset=[key]).sort_values(key, ascending=key == "bonds_exact")
    names = [name_of(r) for r in sub.itertuples()]
    return dict(x=[sub[key].tolist()], y=[names], text=[[format(v, scores[key][1]) for v in sub[key]]],
                **{"marker.color": [[colour_of(m) for m in sub.model]]}), names


first, names = bars("bonds_exact")
fig = go.Figure(go.Bar(x=first["x"][0], y=first["y"][0], text=first["text"][0], orientation="h", textposition="outside",
                       marker_color=first["marker.color"][0], cliponaxis=False,
                       hovertemplate="%{y}: %{x}<extra></extra>"))
buttons = []
for key, (label, fmt) in scores.items():
    data, names = bars(key)
    buttons.append(dict(label=label, method="update",
                        args=[data, {"xaxis.tickformat": fmt, "xaxis.autorange": True, "yaxis.categoryarray": names}]))
fig.update_layout(height=520, title=dict(text="Every model, on the example movies", x=.01), margin=dict(l=220),
                  xaxis=dict(tickformat=".1%"), yaxis=dict(categoryorder="array", categoryarray=names and first["y"][0]),
                  updatemenus=[dict(x=1, xanchor="right", y=1.15, buttons=buttons)])
show(fig, "Every model")
names = {"bonds_exact": "bonds exactly right", "bonds_mae": "bonds, mean absolute error", "kon": "kon error", "koff": "koff error",
         "kdig": "kdig error", "D_anchor": "D_anchor error"}
table = models.set_index("label")[list(scores)].rename(columns=names)
display(table.style.format({c: "{:.1%}" if c == "bonds exactly right" else "{:.3f}" for c in table.columns}, na_rep="–"))
""")
md(r"""
The two solutions at the top are close in every score, and each is ahead in some: v6 in the bonds and in `kdig`,
the second solution in `kon`, `koff` and `D_anchor`. **With three movies per score, these differences are too
small to rank them.** What separates the models with LPS depletion from the others is not in this figure: it is
the test between conditions of `../01_method.ipynb` (section 3.1), which needs no true answer.
""")

# ======================================================================================= Part 6
md(r"""
---
# Part 6. The physics, by hand

Two calculations with the model, to see why it is built this way. They are not measurements, except the points
of the first figure.

**The diffusion law.** The statement of the challenge says `D(k) = D_anchor / k`: then `k · D(k)` would be the
same for every number of bonds. The points, measured with the true bonds of the three example movies, rise. Both
solutions correct the law with one more constant: v6 writes `1/D(k) = k/D_anchor + c`, and the second solution
`D(k) = D_anchor / (k + δ)`, which is the same law with `δ = c · D_anchor`. **Move the slider** from 0, the law of
the statement, until the line follows the points.
""")
co(r"""
measured = pd.read_csv(TABLES / "diffusion_kD.csv")                 # D(k) of the three movies with true bonds
k_axis = np.linspace(1, 6, 101)
law = lambda delta: k_axis * (1 + delta) / (k_axis + delta)         # k D(k) over D(1)
deltas = np.round(np.arange(0, .61, .05), 2)
fitted_delta = float((raw.c * raw.D_anchor).median())               # v6, median of the 150 submitted movies

fig = go.Figure()
for (movie, g), symbol in zip(measured.groupby("pelicula"), ("circle", "square", "diamond")):
    g = g.sort_values("k")
    fig.add_scatter(x=g.k, y=g.kD / g.kD.iloc[0], mode="markers", name=f"{movie}, measured with true bonds",
                    marker=dict(color=ORANGE, size=10, symbol=symbol, line=dict(color="white", width=1)),
                    hovertemplate=f"{movie}<br>k = %{{x}}<br>k·D(k) is %{{y:.2f}} times D(1)<extra></extra>")
fig.add_scatter(x=k_axis, y=law(0.0), mode="lines", line=dict(color=BLUE, width=3), name="the law", hoverinfo="skip")
fig.update_layout(height=500, title=dict(text="k · D(k), relative to one bond", x=.01, y=.97),
                  legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), margin=dict(t=95),
                  xaxis=dict(title="bonds k", dtick=1), yaxis=dict(title="k · D(k) / D(1)", range=[.95, 1.5]),
                  sliders=[dict(active=0, pad=dict(t=45), currentvalue=dict(prefix="δ = c · D_anchor = "),
                                steps=[dict(label=f"{d:.2f}", method="restyle", args=[{"y": [law(d).tolist()]}, [3]]) for d in deltas])])
show(fig, "The diffusion law")
rise = measured.sort_values("k").groupby("pelicula").kD.agg(lambda s: s.iloc[-1] / s.iloc[0] - 1)
print(f"measured rise of k·D(k) from 1 to 6 bonds: {rise.min():.0%} to {rise.max():.0%} in the three movies | "
      f"δ fitted by v6, median of the 150 movies: {fitted_delta:.2f}, which gives a rise of {6 * (1 + fitted_delta) / (6 + fitted_delta) - 1:.0%}")
""")
md(r"""
**How many steps does a decision need?** A single step says little: its length is random, and the levels
overlap. The average of the squared steps over `n` frames is sharper. The figure draws how that average is
distributed for each number of bonds, with the law above and the median constants of our submission. **Move the
slider**: with one step the six curves are one on top of another; with more steps they come apart, the low
levels first, and 5 and 6 bonds last.

The catch is that a particle does not wait. The numbers printed below the figure say for how long a particle
keeps its bonds, and so how many steps the model really has before the level changes.
""")
co(r"""
six = v6[v6.n_binders == 6]
kon_typical, total_typical, D_typical = six.kon.median(), six.total.median(), six.D_anchor.median()
levels = list(range(1, 7))
D_of_k = [D_typical / (k + fitted_delta) for k in levels]              # D(k) = D_anchor / (k + δ)
x = np.logspace(-2.2, 1.3, 240)                                      # mean squared step, µm²
steps_options = [1, 2, 5, 10, 20, 50, 100, 200]


def curves(n):
    # Density of the mean of n squared steps, per decade: each squared step is exponential with mean 4 D dt (dt = 1 s).
    return [np.round(gamma_distribution(a=n, scale=4 * D / n).pdf(x) * x * np.log(10), 4).tolist() for D in D_of_k]


def best_guess(n):
    # Share of right answers of the best possible rule with n steps, if the six levels were equally frequent.
    p = np.array([gamma_distribution(a=n, scale=4 * D / n).pdf(x) for D in D_of_k])
    return float(np.trapezoid(p.max(0), x) / 6)


fig = go.Figure()
for level, y in zip(levels, curves(1)):
    fig.add_scatter(x=x, y=y, mode="lines", line=dict(color=BOND_COLOURS[level - 1], width=3), name=f"{level} bond{'s' * (level > 1)}",
                    hoverinfo="skip")
fig.update_layout(height=520, title=dict(text="What n steps say about the number of bonds", x=.01, y=.97),
                  xaxis=dict(type="log", title="mean squared step over n frames (µm²)"),
                  yaxis=dict(title="probability density, per decade", rangemode="tozero"),
                  legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), margin=dict(t=95),
                  sliders=[dict(active=0, pad=dict(t=50), currentvalue=dict(prefix="steps averaged, n = "),
                                steps=[dict(label=str(n), method="update",
                                            args=[{"y": curves(n)}, {"yaxis.autorange": True}]) for n in steps_options])])
show(fig, "How many steps a decision needs")
print("best possible share of right answers from n steps at a constant level (a calculation with the model, six equally frequent levels):")
print("   " + " | ".join(f"n = {n}: {best_guess(n):.0%}" for n in steps_options))
dwell = [1 / (kon_typical * (6 - k) + total_typical * k) for k in levels]
print(f"how long a particle keeps the same number of bonds (median constants of the {len(six)} submitted movies with N = 6: "
      f"kon {kon_typical:.4f}, koff + kdig {total_typical:.4f} 1/s):")
print("   " + " | ".join(f"{k} bond{'s' * (k > 1)}: {t:.0f} s" for k, t in zip(levels, dwell)))
""")
md(r"""
This is why the accuracy on real movies is what it is. With the typical constants a particle keeps the same
number of bonds for about ten seconds, which at one frame per second is about ten steps, and with ten steps
neighbouring levels still overlap. No model can read every position right; a good one puts its errors one bond
away. That is also why both solutions are hidden
Markov models: they do not decide step by step, they weigh the whole track with the rates at which bonds form
and break.
""")

# ======================================================================================= Part 7
md(r"""
---
# Part 7. Any of the 150 movies, any of its tracks (live)

The bonds of the two submissions are in the repository, so this part needs no dataset. It needs **a running
kernel**: run the notebook, then choose a movie and a track.

Left: the mean number of bonds in the movie over time, from each solution. Middle: one track, v6 in blue and the
second solution in orange. Right: for every position of the movie, the bonds of v6 against those of the second
solution; everything on the diagonal is agreement.

The cell below draws one movie as a still picture, so that the saved notebook shows something. The last cell
makes the controls. The movie drawn first, `OJQYV0`, is the one of `data/` that ends with the least LPS, and
among the movies with `N = 6` it is where the two solutions differ most: v6 reads about 0.4 bonds more. No truth
exists for it, so we cannot say which is closer.
""")
co(r"""
ARCHIVES = {"v6": V6_DIR / "resultados", "second": SECOND_DIR / "v3c_submission" / "resultados"}
dt_of = raw.dt.to_dict()


@lru_cache(maxsize=8)
def both_answers(movie):
    # The bonds of one submitted movie from the two solutions, position by position.
    set_name = v6.set[movie]
    answers = []
    for folder in ARCHIVES.values():
        with zipfile.ZipFile(folder / f"bonds_{set_name}.zip") as archive, archive.open(f"bonds/{movie}.csv") as file:
            answers.append(pd.read_csv(file).sort_values(["track_id", "frame"], kind="stable").reset_index(drop=True))
    a, b = answers
    assert len(a) == len(b) and (a.track_id.values == b.track_id.values).all() and (a.frame.values == b.frame.values).all()
    return a.rename(columns={"bonds": "v6"}).assign(second=b.bonds.values)


def compare(movie, track_number=1):
    d, dt = both_answers(movie), dt_of[movie]
    sizes = d.groupby("track_id").size().sort_values(ascending=False)
    track_id = sizes.index[min(track_number, len(sizes)) - 1]             # tracks from the longest to the shortest
    one = d[d.track_id == track_id]
    top = int(max(d.v6.max(), d.second.max()))
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.9), gridspec_kw=dict(width_ratios=[1, 1.35, .95]))
    minute = (d.frame * dt // 60).astype(int)
    mean = d.groupby(minute)[["v6", "second"]].mean()
    ax[0].plot(mean.index, mean.v6, color=BLUE, lw=2, label="v6")
    ax[0].plot(mean.index, mean.second, color=ORANGE, lw=2, ls="--", label="second solution")
    ax[0].set(xlabel="time (min)", ylabel="mean bonds of the particles", title=f"{movie}: the whole movie")
    ax[0].legend(frameon=False)
    ax[1].step(one.frame * dt, one.v6 + .05, where="post", color=BLUE, lw=1.8, label="v6")
    ax[1].step(one.frame * dt, one.second - .05, where="post", color=ORANGE, lw=1.8, label="second solution")
    ax[1].set(xlabel="time in the movie (s)", ylabel="bonds", ylim=(.5, max(top, 6) + .5),
              title=f"track {track_id}: {len(one)} positions, the same bonds in {np.mean(one.v6 == one.second):.0%}")
    ax[1].legend(frameon=False, ncol=2, loc="upper left", fontsize=8)
    joint = pd.crosstab(d.v6, d.second).reindex(index=range(1, top + 1), columns=range(1, top + 1), fill_value=0) / len(d)
    ax[2].imshow(joint.to_numpy(), origin="lower", cmap="Blues", extent=(.5, top + .5, .5, top + .5))
    ax[2].set(xlabel="bonds, second solution", ylabel="bonds, v6",
              title=f"same bonds in {np.mean(d.v6 == d.second):.1%} of {len(d):,} positions")
    ax[2].grid(False)
    for a in ax[:2]:
        a.grid(alpha=.25)
        a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.show()
    row = pd.DataFrame({"v6": v6.loc[movie, ["kon", "koff", "kdig", "D_anchor"]], "second solution": second.loc[movie, ["kon", "koff", "kdig", "D_anchor"]]}).T
    print(f"{movie} ({condition[movie]}, N = {v6.n_binders[movie]}, dt = {dt:g} s): {len(sizes)} tracks")
    print(row.astype(float).round(5).to_string())


compare("OJQYV0")       # the movie of data/ that ends with the least LPS
""")
co(r"""
import ipywidgets as widgets

order = agreement.sort_values(["set", "condition", "agree"]).index
movie_menu = widgets.Dropdown(options=[(f"{m} · {condition[m]} · N = {v6.n_binders[m]} · same bonds {agreement.agree[m]:.0%}", m) for m in order],
                              value="OJQYV0", description="movie", layout=widgets.Layout(width="520px"))
track_slider = widgets.IntSlider(value=1, min=1, max=200, description="track", continuous_update=False,
                                 layout=widgets.Layout(width="520px"))
widgets.interact(compare, movie=movie_menu, track_number=track_slider);
""")
md(r"""
---
## Where each interactive piece lives

| Piece | File | To use it outside this notebook |
|---|---|---|
| Viewer of v6 | `v6_hmm/visor/visor_v6.html` | download it and open it in a browser; `exportar_visor.py` exports other movies |
| Track explorer of the second solution | `lps_depletion_hmm/docs/explorer.html` | open it in a browser; `bondkin.explorer.show()` builds it for other movies |
| Figures of Parts 2 and 4 to 7 | this notebook, built by `summary/scripts/build_interactive.py` | they read the tables of `summary/data/` and the two submissions |
""")


def build(out=NOTEBOOK, timeout=7200):
    from nbclient import NotebookClient

    nb = nbf.v4.new_notebook(cells=C)
    nb.metadata.kernelspec = dict(display_name="Python 3", language="python", name="python3")
    NotebookClient(nb, timeout=timeout, resources={"metadata": {"path": str(HERE / "more")}}).execute()
    nbf.write(nb, out)
    return nb


if __name__ == "__main__":
    assert os.environ.get("P1_DATOS"), "set P1_DATOS to the public/ folder of the dataset"
    nb = build()
    print("written", NOTEBOOK.name, len(nb.cells), "cells,", round(NOTEBOOK.stat().st_size / 1e6, 1), "MB")
