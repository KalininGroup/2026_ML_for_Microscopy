"""Demo for challenge 1.10: upload a short TEM series, ask what changed.

Verdict + the exact evidence for it + the frames it came from. The app may say
"not sure"; predictions.csv never abstains, because the scorer needs a label.
"""
from __future__ import annotations

from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd

from src import tem_series as ts
from src import tem_model as tm

ROOT = Path(__file__).resolve().parent
ART = joblib.load(ROOT / "models" / "tem_origin.joblib")

# Calibrated once, on the dev cases labelled `sample` (tem_series.fit_sign).
SIGN = -1.0

_CACHE: dict[str, dict] = {}


# --------------------------------------------------------------- helpers

def _path(f):
    """Gradio 6 hands back FileData(path=...) or ListFiles(root=[...]), not a plain path."""
    if isinstance(f, str):
        return f
    if isinstance(f, (list, tuple)):
        return _path(f[0]) if f else ""
    root = getattr(f, "root", None)
    if root is not None:
        return _path(root)
    for attr in ("path", "name"):
        v = getattr(f, attr, None)
        if isinstance(v, str):
            return v
    return str(f)


def _meta():
    """case -> (pixel_A, specimen, split), straight from cases.csv.

    The single-series tab runs off the saved model and needs none of the 90
    feature extractions, so the app starts instantly; the batch tab pays for
    them on its first click.
    """
    if "meta" not in _CACHE:
        try:
            cases, _ = ts.load_cases()
            _CACHE["meta"] = {c: (float(v["pixel_A"]), v["specimen"], v["split"])
                              for c, v in cases.items()}
        except Exception as exc:                     # noqa: BLE001
            print(f"[demo] cases.csv unavailable ({exc}); example picker disabled")
            _CACHE["meta"] = {}
    return _CACHE["meta"]


def _rows():
    """Dev+test rows, computed once. None if the challenge data is absent."""
    if "rows" not in _CACHE:
        try:
            rows, _ = tm.build_rows()
        except Exception as exc:                     # noqa: BLE001
            print(f"[demo] challenge data unavailable ({exc}); batch tab disabled")
            rows = None
        _CACHE["rows"] = rows
    return _CACHE["rows"]


def _strip(frames):
    """Five frames plus the first-to-last difference, contrast stretched."""
    f = np.asarray(frames, float)

    def norm(a):
        lo, hi = np.percentile(a, [1, 99])
        return np.clip((a - lo) / (hi - lo + 1e-9), 0.0, 1.0)

    tiles = [norm(x) for x in f]
    if len(f) > 1:
        tiles.append(norm(f[-1] - f[0]))
    h, w = tiles[0].shape
    gap = 3
    out = np.ones((h, (w + gap) * len(tiles) - gap), np.float32)
    for i, t in enumerate(tiles):
        out[:, i * (w + gap): i * (w + gap) + w] = t
    return np.repeat(out[:, :, None], 3, axis=2)


def _probs_table(probs):
    return pd.DataFrame({"origin": list(probs), "probability": [round(v, 3) for v in probs.values()]})


# --------------------------------------------------------------- single

def analyse(npz, pixel_A, specimen):
    path = _path(npz) if npz else ""
    if not path:
        raise gr.Error("No series loaded. Pick a dev example on the left, or upload an .npz.")
    try:
        with np.load(path) as d:
            frames = np.asarray(d["frames"])
            stage = np.asarray(d["stage_nm"], float)
    except KeyError as exc:
        raise gr.Error(f"The archive is missing {exc}. It needs `frames` (n, H, W) and "
                       "`stage_nm` (n, 2), as in the challenge data.") from exc
    except Exception as exc:                     # corrupt zip, wrong extension, missing file
        raise gr.Error(f"Could not read that file as .npz ({exc}).") from exc

    if frames.ndim != 3 or len(frames) != len(stage):
        raise gr.Error(f"`frames` is {frames.shape}, `stage_nm` is {stage.shape}; "
                       "expected (n, H, W) and (n, 2) with the same n.")
    if not pixel_A:
        raise gr.Error("Set the pixel size — it lives in cases.csv, not in the .npz.")

    fx = ts.features(frames, stage, float(pixel_A), SIGN)

    label, conf, probs, layer = tm.predict(fx, specimen, ART["scaler"], ART["clf"])
    exp = tm.explain(fx, label, ART["scaler"], ART["clf"])

    if conf < tm.CONF_FLOOR:
        head = f"## not sure\n### best guess: `{label}` &nbsp;·&nbsp; only {conf:.0%} confident"
    else:
        head = f"## {label}\n### confidence {conf:.0%}"

    body = tm.format_explanation(exp, label, conf)
    note = ("decided by the drift rule" if layer == "rule"
            else "decided by the model (8 features)")
    text = f"{head}\n\n```\n{body}\n```\n\n*{note}. Thickness-style abstention: " \
           f"below {tm.CONF_FLOOR:.0%} the demo refuses to call it.*"
    return text, _strip(frames), _probs_table(probs)


def load_example(case):
    v = _meta().get(case)
    if not v:                                        # not in cases.csv
        raise gr.Error(f"{case} is not listed in cases.csv, so its pixel size is unknown.")
    path = ts.ROOT / "data" / "series" / f"{case}.npz"
    if not path.exists():
        raise gr.Error(f"No series file at {path}.")
    return str(path), float(v[0]), v[1]


# ---------------------------------------------------------------- batch

def batch():
    rows = _rows()
    if not rows:
        return "Challenge data not present in `data/`.", pd.DataFrame()

    out = []
    for r in rows:
        label, conf, _, layer = tm.predict(r, r["specimen"], ART["scaler"], ART["clf"])
        out.append({"case": r["case"], "specimen": r["specimen"],
                    "truth": r["label"] or "(test)", "called": label,
                    "conf": round(conf, 2), "by": layer})
    df = pd.DataFrame(out)
    dev = df[df["truth"] != "(test)"]
    acc = 100 * (dev["called"] == dev["truth"]).mean() if len(dev) else float("nan")
    msg = (f"{len(df)} series · dev accuracy (in-sample, not the LOO score) {acc:.0f}% · "
           f"refusals at {tm.CONF_FLOOR:.0%}: {int((df['conf'] < tm.CONF_FLOOR).sum())}")
    return msg, df


# ------------------------------------------------------------------ ui

def build():
    meta = _meta()
    choices = sorted(c for c, v in meta.items() if v[2] == "dev")
    first = choices[0] if choices else None
    series = str(ts.ROOT / "data" / "series" / f"{first}.npz") if first else None
    pix0, spec0 = (meta[first][0], meta[first][1]) if first else (0.89, "gr")

    with gr.Blocks(title="sample / instrument / beam") as ui:
        gr.Markdown(
            "## Is this change the specimen, the microscope, or the beam?\n"
            "A dev series is preloaded — press **analyse**, or upload your own .npz containing "
            "`frames` and `stage_nm`. The verdict comes with the exact decomposition of the "
            "model's own decision, not a summary written afterwards."
        )
        with gr.Tab("Single series"):
            with gr.Row():
                with gr.Column(scale=1):
                    file = gr.File(label="series .npz", file_types=[".npz"], type="filepath",
                                   value=series)
                    pix = gr.Number(value=pix0,
                                    label="pixel size (Å/px) — from cases.csv, not the .npz")
                    spec = gr.Dropdown(choices=list(ts.ALLOWED), value=spec0,
                                       label="specimen — from cases.csv")
                    if choices:
                        pick = gr.Dropdown(choices=choices, value=first,
                                           label="or load a dev example")
                        pick.change(load_example, pick, [file, pix, spec])
                    go = gr.Button("analyse", variant="primary")
                with gr.Column(scale=2):
                    verdict = gr.Markdown()
                    strip = gr.Image(label="frames 0-4 and the first→last difference",
                                     type="numpy", height=140)
                    probs = gr.Dataframe(label="class probabilities", interactive=False)
            go.click(analyse, [file, pix, spec], [verdict, strip, probs])

        with gr.Tab("All cases"):
            gr.Markdown("Features for all 90 series are computed on the first click "
                        "(a few seconds). Dev accuracy here is in-sample; the number to quote "
                        "is the leave-one-out 74.5.")
            b = gr.Button("run all available series")
            msg = gr.Markdown()
            table = gr.Dataframe(interactive=False)
            b.click(batch, None, [msg, table])
    return ui


if __name__ == "__main__":
    build().launch()