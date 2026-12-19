"""Interactive explorer of single tracks: one page, as a file or as a notebook output.

For a few tracks of one or several movies the page shows the path coloured by the decoded bond
count, the full posterior P(k | track) at every position, the step lengths, the movie's LPS clock
c(t) and its submitted parameters with their 90 % intervals. A slider and a play button move
along the track. The same page is

- ``docs/explorer.html`` (``scripts/make_explorer.py``: eight movies, six tracks each), and
- the output of a notebook cell (``Explorer._repr_html_``: the page inside an ``<iframe srcdoc>``,
  so it keeps working in the saved notebook without a kernel).

Two ways in::

    from bondkin import explorer
    explorer.show()                                   # the eight movies of docs/explorer.html
    explorer.show("8UY7RY", n_tracks=3)               # any of the 156 movies, from its stored fit
    explorer.show(("examples_bonds", "BWPU3Z"), track_ids=[17, 40])   # chosen tracks
    explorer.show_posterior(st, gamma)                # arrays in hand (a fit made in the session)

Nothing is fitted here. ``stored_movie`` recomputes the posterior with
``bondkin.fit.posterior_movie`` from the stored fits (``data/processed/fits/v4``, the fits behind
the submitted bonds) and checks it against the stored decode (``posteriors/v4``); c(t) comes from
the stored depletion profiles (``bondkin.viz.clock_curves``) and the parameters from
``results/tables/kinetics_v5.csv``. ``show_posterior`` draws what it is given and shows neither
clock nor answers. Bond counts are model-based estimates; truth is drawn where it exists (the
bond examples, simulated movies).

Tracks: unless ``track_ids`` names them, the ``n_tracks`` tracks of 80–450 positions with the
widest range of decoded k (ties: longer first; if no track has 80–450 positions, all tracks are
candidates). They are illustrations, not a random sample; the page gives the share exact per
track and per movie where truth exists. Deterministic (no random numbers).

Colours: the path uses the bond scale of the figures (``viz.bond_colors``, reversed viridis: light
green for k = 1, dark purple for the top of the scale; F3 and its animation use the same). The
scale runs from k = 1 to the largest k decoded anywhere in the movie (``viz.bond_scale_top``: at
least 6, so N for every N = 6 movie); in the N = 18 movies no position is decoded above k ≈ 10.
The same k keeps the same colour in every track of a movie; the legend says where the scale stops.

The page loads plotly.js from its CDN (pinned to the version bundled with the installed plotly
package); ``offline=True`` embeds the library instead (about 5 MB, for use without a network).
Units: positions µm, times s, rates 1/s, D µm²/s.
"""

from __future__ import annotations

import html
import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

import bondkin
from bondkin import viz
from bondkin.fit import MovieFit, posterior_movie
from bondkin.prep import MovieSteps, prepare_movie

FIT_VERSION = "v4"
TEMPLATE = Path(__file__).with_name("explorer_template.html")
N_TRACKS, MIN_POS, MAX_POS = 6, 80, 450
UNITS = {"kon": "1/s", "koff": "1/s", "kdig": "1/s", "D_anchor": "µm²/s"}
FRAME_HEIGHT_PX = 1060      # before the page reports its own height (two-column layout)
_MARKS = ("<!--__PLOTLY__-->", "/*__DATA__*/null", "<body>")
_FALLBACK = ("Interactive track explorer: this output needs a notebook front end that runs "
             "JavaScript. Run the cell or trust the notebook (JupyterLab, VS Code), or open "
             "docs/explorer.html in a browser.")


# ---- which movies, which tracks ---------------------------------------------------------------
def kinetics_table() -> pd.DataFrame:
    """The submitted parameters, their intervals and classes (results/tables/kinetics_v5.csv)."""
    return pd.read_csv(viz.TABLES / "kinetics_v5.csv")


def default_movies(kin: pd.DataFrame | None = None) -> list[tuple[str, str]]:
    """The bond examples, then one movie per contrasting setting (first by movie id)."""
    kin = kinetics_table() if kin is None else kin
    data = bondkin.load_movies("data")
    first = lambda cid: sorted(data[data.condition_id == cid].movie_id)[0]  # noqa: E731
    test18 = sorted(kin[(kin.set == "test") & (kin.n_binders == 18)].movie_id)[0]
    return [("examples_bonds", "9HV39E"), ("examples_bonds", "8PXAOX"),
            ("examples_bonds", "BWPU3Z"), ("data", first("C13")), ("data", first("C01")),
            ("data", first("C10")), ("data", first("C11")), ("test", test18)]


def pick_tracks(st: MovieSteps, k_mode: np.ndarray, n_tracks: int = N_TRACKS,
                min_pos: int = MIN_POS, max_pos: int = MAX_POS) -> list[int]:
    """Indices (into ``st.track_ids``) of the tracks drawn by default, in track-id order: of the
    tracks with ``min_pos``–``max_pos`` positions, the ``n_tracks`` with the widest range of
    decoded k (ties: longer first). If no track has that length, every track is a candidate."""
    span = np.array([np.ptp(k_mode[st.track_slice(j)]) for j in range(st.n_tracks)])
    cand = np.flatnonzero((st.n_pos >= min_pos) & (st.n_pos <= max_pos))
    if cand.size == 0:
        cand = np.arange(st.n_tracks)
    order = cand[np.lexsort((-st.n_pos[cand], -span[cand]))][:n_tracks]
    return sorted((int(j) for j in order), key=lambda j: st.track_ids[j])


def _track_indices(st: MovieSteps, track_ids: Iterable[int]) -> list[int]:
    out = []
    for tid in track_ids:
        hit = np.flatnonzero(st.track_ids == tid)
        if hit.size != 1:
            raise KeyError(f"{st.movie_id}: no track with track_id {tid}")
        out.append(int(hit[0]))
    return out


# ---- payload ----------------------------------------------------------------------------------
def track_payload(st: MovieSteps, j: int, gamma: np.ndarray) -> dict:
    """One track for the page: times since landing (s), positions and step lengths (µm), decoded
    k with its probability, posterior mean, P(k | track) up to one level above the largest k of
    the track (decoded or true), and the truth where the movie has it."""
    sl = st.track_slice(j)
    n_sites = gamma.shape[1]
    g = gamma[sl]
    k_mode = g.argmax(1) + 1
    t = (st.frame[sl] - st.frame[sl][0]) * st.dt_s
    x, y = st.x_um[sl], st.y_um[sl]
    step = np.r_[np.nan, np.hypot(np.diff(x), np.diff(y))]
    truth = None if st.bonds is None else st.bonds[sl]
    k_top = int(min(n_sites, max(k_mode.max(), 0 if truth is None else truth.max()) + 1))
    tr = {"label": f"track {st.track_ids[j]} ({st.n_pos[j]} positions, "
                   f"decoded k {k_mode.min()}–{k_mode.max()})",
          "t0": round(float(st.frame[sl][0] * st.dt_s), 2),
          "t": np.round(t, 2).tolist(), "x": np.round(x, 3).tolist(),
          "y": np.round(y, 3).tolist(),
          "step": [None if np.isnan(v) else round(float(v), 3) for v in step],
          "k": k_mode.tolist(), "p": np.round(g.max(1), 3).tolist(),
          "kmean": np.round(g @ np.arange(1, n_sites + 1), 3).tolist(),
          "P": np.round(g[:, :k_top].T, 3).tolist(),
          "truth": None if truth is None else truth.tolist()}
    if truth is not None:
        tr["share_exact"] = round(float((k_mode == truth).mean()), 3)
    return tr


def movie_payload(st: MovieSteps, gamma: np.ndarray, *, label: str | None = None,
                  class_label: str | None = None, facts: str | None = None,
                  note: str | None = None, track_ids: Sequence[int] | None = None,
                  n_tracks: int = N_TRACKS, clock: dict | None = None,
                  answers: list[dict] | None = None) -> dict:
    """One movie for the page, from arrays: ``st`` (``bondkin.prep``) and its posterior ``gamma``
    (``posterior_movie``: shape (positions, N), column j for k = j + 1). ``clock`` (keys t, c, lo,
    hi: times in s and the share of LPS left) and ``answers`` (name, unit, value, lo, hi) are
    optional: without them the page shows neither the LPS clock nor the parameter table."""
    n_sites = gamma.shape[1]
    if gamma.shape[0] != st.n_positions:
        raise ValueError(f"gamma has {gamma.shape[0]} rows, the movie {st.n_positions} positions")
    k_mode = gamma.argmax(1) + 1
    idx = (pick_tracks(st, k_mode, n_tracks) if track_ids is None
           else _track_indices(st, track_ids))
    if facts is None:
        facts = (f"{st.n_tracks} tracks, {st.n_positions:,} positions, frame interval "
                 f"{st.dt_s:g} s. N = {n_sites}.")
    if note is None:
        note = ("No truth exists for this movie: the bond counts are model-based estimates."
                if st.bonds is None else
                f"Truth known: share of positions decoded exactly on the whole movie "
                f"{float((k_mode == st.bonds).mean()):.3f}.")
    truth_tag = "truth known" if st.bonds is not None else "no truth"
    return {"id": st.movie_id,
            "label": f"{st.movie_id} (N = {n_sites}, {truth_tag})" if label is None else label,
            "class_label": f"N = {n_sites}" if class_label is None else class_label,
            "n_sites": n_sites, "facts": facts, "note": note,
            "colors": viz.bond_colors(viz.bond_scale_top(n_sites, k_mode.max())),
            "answers": answers, "clock": clock,
            "tracks": [track_payload(st, j, gamma) for j in idx]}


def stored_fit(set_name: str, movie_id: str, version: str = FIT_VERSION) -> MovieFit:
    """A movie's stored fit (written by ``scripts/run_fit.py``): the summary ``.json`` and the
    per-track mobility scales of ``_tracks.parquet`` (as ``scripts/run_decode.py`` reads them)."""
    d = bondkin.PROCESSED_DIR / "fits" / version / set_name
    summary = json.loads((d / f"{movie_id}.json").read_text())
    tr = pd.read_parquet(d / f"{movie_id}_tracks.parquet")
    fields = set(MovieFit.__dataclass_fields__) - {"x_hat", "x_sd"}
    return MovieFit(**{k: v for k, v in summary.items() if k in fields},
                    x_hat=tr["x_hat"].to_numpy(), x_sd=tr["x_sd"].to_numpy())


def stored_movie(set_name: str, movie_id: str, kin: pd.DataFrame | None = None,
                 cond: pd.DataFrame | None = None, track_ids: Sequence[int] | None = None,
                 n_tracks: int = N_TRACKS, fit_version: str = FIT_VERSION,
                 verbose: bool = False) -> dict:
    """One movie for the page from the stored pipeline outputs: posterior recomputed from the
    stored fit and required to reproduce the stored decode (≥ 99.9 % of positions, else
    ``RuntimeError``), c(t) from the stored depletion profile, answers from ``kin``."""
    kin = kinetics_table() if kin is None else kin
    cond = bondkin.load_conditions() if cond is None else cond
    st = prepare_movie(set_name, movie_id)
    fit = stored_fit(set_name, movie_id, fit_version)
    gamma = posterior_movie(st, fit)
    n_sites = fit.n_sites
    k_mode = gamma.argmax(1) + 1
    stored = pd.read_parquet(bondkin.PROCESSED_DIR / "posteriors" / fit_version / set_name /
                             f"{movie_id}.parquet")
    same = float((stored.k_mode.to_numpy() == k_mode).mean())
    if same < 0.999:
        raise RuntimeError(f"{movie_id}: recomputed decode differs from the stored one ({same})")

    row = kin[(kin.set == set_name) & (kin.movie_id == movie_id)].iloc[0]
    cls = str(row["class"])
    setting = viz.setting_label(cond.loc[cls])
    known_class = set_name != "test"
    class_label = (f"{cls}: {setting}" if known_class
                   else f"test movie, most probable class {cls}: {setting}")
    cv = viz.clock_curves(set_name, movie_id, n_points=61)
    b, lo, hi = cv["bind_c"]
    facts = (f"{st.n_tracks} tracks, {st.n_positions:,} positions, frame interval "
             f"{st.dt_s:g} s. N = {n_sites} "
             + ("(given by the condition)" if known_class else "(inferred from the motion)")
             + f". LPS left at the movie end: c(T) = {b:.2f} [{lo:.2f}, {hi:.2f}].")
    note = ("No truth exists for this movie: the bond counts are model-based estimates."
            if st.bonds is None else
            f"Bond example: share of positions decoded exactly on the whole movie "
            f"{float((k_mode == st.bonds).mean()):.3f} (partly in-sample: δ and the "
            f"particle-scale spread were measured on the bond examples).")
    if float(row["kdig"]) <= 0:
        note += " kdig is answered exactly 0: its class shows no cleavage."
    answers = [{"name": p, "unit": UNITS[p], "value": float(row[p]),
                "lo": None if pd.isna(row[f"{p}_lo90"]) else float(row[f"{p}_lo90"]),
                "hi": None if pd.isna(row[f"{p}_hi90"]) else float(row[f"{p}_hi90"])}
               for p in ("kon", "koff", "kdig", "D_anchor")]
    clock = {"t": np.round(cv["t_s"], 1).tolist(), "c": np.round(cv["bind"], 4).tolist(),
             "lo": np.round(cv["bind_lo"], 4).tolist(), "hi": np.round(cv["bind_hi"], 4).tolist()}
    truth_tag = "truth known" if st.bonds is not None else "no truth"
    payload = movie_payload(
        st, gamma, label=f"{movie_id}: {setting} ({cls}, {truth_tag})", class_label=class_label,
        facts=facts, note=note, track_ids=track_ids, n_tracks=n_tracks, clock=clock,
        answers=answers)
    if verbose:
        print(f"{set_name}/{movie_id}: {len(payload['tracks'])} tracks, N = {n_sites}, "
              f"decode = stored in {same:.4%} of positions")
    return payload


# ---- page -------------------------------------------------------------------------------------
def plotly_tag(offline: bool = False) -> str:
    """The ``<script>`` that brings plotly.js: its CDN (version of the installed plotly package)
    or, offline, the library itself."""
    import plotly.offline as po

    if offline:
        return f"<script>{po.get_plotlyjs()}</script>"
    return (f'<script src="https://cdn.plot.ly/plotly-{po.get_plotlyjs_version()}.min.js" '
            f'charset="utf-8"></script>')


def render(payload: dict, offline: bool = False, embed: bool = False) -> str:
    """The page as one HTML document. ``embed``: the notebook variant (no page title, lead text
    or footnotes: the notebook's own cells carry them)."""
    page = TEMPLATE.read_text()
    for mark in _MARKS:
        if page.count(mark) != 1:
            raise RuntimeError(f"template marker {mark!r} not found exactly once")
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    if embed:
        page = page.replace("<body>", '<body class="embed">')
    return page.replace("<!--__PLOTLY__-->", plotly_tag(offline)).replace("/*__DATA__*/null", data)


class Explorer:
    """The explorer of some movies. In a notebook the object displays itself (the page inside an
    ``<iframe srcdoc>``: it runs in the browser, so it also works in the saved notebook once the
    notebook is trusted); ``save`` writes the standalone page."""

    def __init__(self, movies: list[dict], offline: bool = False,
                 height_px: int = FRAME_HEIGHT_PX):
        if not movies:
            raise ValueError("no movie to show")
        self.movies, self.offline, self.height_px = movies, offline, height_px

    @property
    def payload(self) -> dict:
        return {"movies": self.movies}

    @property
    def n_tracks(self) -> int:
        return sum(len(m["tracks"]) for m in self.movies)

    def html(self, embed: bool = False, offline: bool | None = None) -> str:
        return render(self.payload, self.offline if offline is None else offline, embed)

    def save(self, path: Path, offline: bool | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.html(offline=offline))
        return path

    def _repr_html_(self) -> str:
        return (f'<iframe srcdoc="{html.escape(self.html(embed=True), quote=True)}" '
                f'title="Bond explorer" style="width: 100%; height: {self.height_px}px; '
                f'border: 0;">{_FALLBACK}</iframe>')

    def __repr__(self) -> str:
        return (f"Explorer({len(self.movies)} movies, {self.n_tracks} tracks: "
                + ", ".join(m["id"] for m in self.movies) + ")")


def _resolve(movie, kin: pd.DataFrame) -> tuple[str, str]:
    """("set", "movie_id") from a pair or from a bare movie id (looked up in ``kin``)."""
    if isinstance(movie, str):
        sets = kin[kin.movie_id == movie].set.unique()
        if len(sets) == 0:
            raise KeyError(f"no movie {movie!r} in the kinetics table")
        if len(sets) > 1:
            raise KeyError(f"movie {movie!r} is in {len(sets)} sets: give (set, movie_id)")
        return str(sets[0]), movie
    set_name, movie_id = movie
    return str(set_name), str(movie_id)


def show(movies=None, track_ids: Sequence[int] | None = None, n_tracks: int = N_TRACKS,
         offline: bool = False, verbose: bool = False) -> Explorer:
    """The explorer of stored movies. ``movies``: None (the eight movies of docs/explorer.html),
    a movie id, a ``(set, movie_id)`` pair, or a list of either. ``track_ids`` names the tracks
    of a single movie; otherwise ``n_tracks`` are picked per movie (``pick_tracks``)."""
    kin, cond = kinetics_table(), bondkin.load_conditions()
    if movies is None:
        pairs = default_movies(kin)
    elif isinstance(movies, str) or (isinstance(movies, tuple) and len(movies) == 2
                                     and all(isinstance(v, str) for v in movies)):
        pairs = [_resolve(movies, kin)]
    else:
        pairs = [_resolve(m, kin) for m in movies]
    if track_ids is not None and len(pairs) != 1:
        raise ValueError("track_ids names the tracks of one movie: give a single movie")
    return Explorer([stored_movie(s, m, kin, cond, track_ids, n_tracks, verbose=verbose)
                     for s, m in pairs], offline)


def show_posterior(st: MovieSteps, gamma: np.ndarray, offline: bool = False,
                   **payload_kwargs) -> Explorer:
    """The explorer of one movie from arrays in hand (``movie_payload``): for a fit made in the
    session or a simulated movie. No LPS clock and no answers unless they are passed."""
    return Explorer([movie_payload(st, gamma, **payload_kwargs)], offline)
