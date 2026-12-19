"""Interactive demo: upload a micrograph, segment it, measure it.

Run with:
    python app.py

The app is deliberately honest about imbalance: the foreground fraction is
reported next to every result, and the status line switches from "Dice is
usable" to "judge by object counts" based on the measured value, not on an
assumption about the dataset.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

from src import features, foundation, segment, viz

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs" / "measurements"
OUTPUTS.mkdir(parents=True, exist_ok=True)

DEVICE = os.environ.get("MICROCV_DEVICE", "auto")

METHODS = [
    "cellpose (zero-shot AI)",
    "watershed (classical)",
    "threshold (classical)",
]
CHANNELS = ["auto (luminance)", "red", "green", "blue"]


def _prepare(image, channel="auto (luminance)"):
    """Gradio image (uint8 RGB) -> normalised float32 grayscale (H, W)."""
    x = np.asarray(image)

    if x.dtype == np.uint8:
        x = x.astype(np.float32) / 255.0
    else:
        x = x.astype(np.float32)
        if x.max() > 1.5:
            x /= 255.0

    if x.ndim == 3:
        if channel == "red":
            x = x[..., 0]
        elif channel == "green":
            x = x[..., 1]
        elif channel == "blue":
            x = x[..., 2]
        else:
            x = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]

    # Robust contrast stretch: 1st-99.5th percentile, then clip.
    lo, hi = np.percentile(x, [1.0, 99.5])
    if hi > lo:
        x = (x - lo) / (hi - lo)

    return np.clip(x, 0.0, 1.0).astype(np.float32)


def _imbalance_note(fraction):
    if fraction <= 0:
        return (
            "**No foreground detected.** Try another threshold, invert the "
            "image, or lower `cellprob_threshold` for Cellpose."
        )
    if fraction < 0.01:
        return (
            f"**Severe imbalance:** foreground is {fraction:.2%} of pixels. "
            "Predicting all background would score >99% pixel accuracy, so "
            "judge this result by object counts and object-level F1, not accuracy."
        )
    if fraction < 0.05:
        return (
            f"**Moderate imbalance:** foreground is {fraction:.2%}. Dice is "
            "usable, but object-level precision/recall is more informative."
        )
    return f"Foreground is {fraction:.2%} — roughly balanced at pixel level."


def synthetic_micrograph(size=512, n_cells=45, seed=0):
    """A labelled-free demo image so the app works before real data arrives."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]

    image = np.full((size, size), 0.06, dtype=np.float32)
    image += 0.04 * np.exp(
        -((yy - size * 0.3) ** 2 + (xx - size * 0.6) ** 2)
        / (2 * (size * 0.35) ** 2)
    )
    for _ in range(n_cells):
        cy, cx = rng.integers(20, size - 20, size=2)
        radius = rng.integers(8, 18)
        amplitude = rng.uniform(0.4, 0.9)
        image += amplitude * np.exp(
            -((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * (radius * 0.7) ** 2)
        )

    image += rng.normal(0.0, 0.012, image.shape)
    image = np.clip(image, 0.0, 1.0)

    rgb = np.stack([0.85 * image, image, 0.75 * image], axis=-1)
    return (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)


def run(
    image,
    channel,
    method,
    diameter,
    min_size,
    threshold_method,
    invert,
    min_area,
    compare,
):
    if image is None:
        raise gr.Error("Upload a micrograph (or click 'Load synthetic example').")

    gray = _prepare(image, channel)
    started = time.perf_counter()

    try:
        if method == METHODS[0]:
            if not foundation.available():
                raise gr.Error(
                    "Cellpose is not installed. Run: uv pip install cellpose"
                )
            labels = foundation.segment_cellpose(
                gray,
                diameter=None if diameter <= 0 else float(diameter),
                min_size=int(min_size),
                device=DEVICE,
            )
        elif method == METHODS[1]:
            labels = segment.segment(
                gray,
                method="watershed",
                min_area=int(min_area),
                threshold_method=threshold_method,
                invert=invert,
            )
        else:
            labels = segment.segment(
                gray,
                method="threshold",
                min_area=int(min_area),
                threshold_method=threshold_method,
                invert=invert,
            )
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f"{type(exc).__name__}: {exc}") from exc

    elapsed = time.perf_counter() - started

    table = features.measure_objects(labels, image=gray)
    summary = features.summarise(labels, image=gray)
    summary["method"] = method
    summary["device"] = DEVICE if method == METHODS[0] else "cpu"
    summary["seconds"] = round(elapsed, 2)

    overlay = viz.overlay_labels(gray, labels)

    display = overlay
    if compare and method != METHODS[1]:
        classical = segment.segment(
            gray,
            method="watershed",
            min_area=int(min_area),
            threshold_method=threshold_method,
            invert=invert,
        )
        display = np.concatenate(
            [
                viz.to_rgb(gray),
                viz.overlay_labels(gray, labels),
                viz.overlay_labels(gray, classical),
            ],
            axis=1,
        )

    frame = pd.DataFrame(table)
    for column in frame.columns:
        if pd.api.types.is_float_dtype(frame[column]):
            frame[column] = frame[column].round(3)

    csv_path = OUTPUTS / f"{method.split()[0]}_{int(time.time())}.csv"
    frame.to_csv(csv_path, index=False)

    status = (
        f"### {method}\n"
        f"**{summary['n_objects']} objects** · "
        f"foreground **{summary['foreground_fraction']:.2%}** · "
        f"{elapsed:.1f} s\n\n"
        f"{_imbalance_note(summary['foreground_fraction'])}"
    )

    return (
        (np.clip(overlay, 0.0, 1.0) * 255).astype(np.uint8),
        (np.clip(display, 0.0, 1.0) * 255).astype(np.uint8),
        summary,
        frame,
        str(csv_path),
        status,
    )


with gr.Blocks(title="microcv · microscopy segmentation") as demo:
    gr.Markdown(
        "# microcv\n"
        "Segment objects in a micrograph, then measure them. "
        "The AI path (Cellpose-SAM) is zero-shot; the classical paths are the "
        "baselines it has to beat. Every result reports the measured foreground "
        "fraction so you can see how imbalanced the image is."
    )

    with gr.Row():
        with gr.Column(scale=1):
                
            image = gr.Image(
            value=synthetic_micrograph(),
            type="numpy",
            image_mode="RGB",
            label="Micrograph",
            height=400,
            sources=["upload", "clipboard"],
            )
            synthetic_button = gr.Button("Load synthetic example")

            channel = gr.Dropdown(CHANNELS, value=CHANNELS[0], label="Channel")
            method = gr.Dropdown(METHODS, value=METHODS[0], label="Method")

            with gr.Accordion("Parameters", open=True):
                diameter = gr.Slider(
                    0, 200, value=0, step=1,
                    label="Cellpose diameter (px, 0 = auto)",
                )
                min_size = gr.Slider(
                    0, 500, value=15, step=5,
                    label="Cellpose minimum object size (px)",
                )
                threshold_method = gr.Dropdown(
                    ["otsu", "li", "yen", "fixed"],
                    value="otsu",
                    label="Classical threshold",
                )
                invert = gr.Checkbox(
                    value=False,
                    label="Dark objects on a bright background",
                )
                min_area = gr.Slider(
                    0, 500, value=30, step=5,
                    label="Classical minimum object area (px)",
                )
                compare = gr.Checkbox(
                    value=True,
                    label="Compare with classical watershed",
                )

            run_button = gr.Button("Segment", variant="primary")

        with gr.Column(scale=1):
            overlay = gr.Image(label="Prediction", height=400)
            status = gr.Markdown()
            summary = gr.JSON(label="Summary")

    comparison = gr.Image(label="Raw  |  selected method  |  classical watershed")
    table = gr.Dataframe(label="Per-object measurements", interactive=False)
    csv_file = gr.File(label="Download measurements (CSV)")

    synthetic_button.click(synthetic_micrograph, inputs=[], outputs=[image])

    run_button.click(
        fn=run,
        inputs=[
            image, channel, method, diameter, min_size,
            threshold_method, invert, min_area, compare,
        ],
        outputs=[overlay, comparison, summary, table, csv_file, status],
    )


if __name__ == "__main__":
    demo.queue()
    demo.launch(inbrowser=True, show_error=True)