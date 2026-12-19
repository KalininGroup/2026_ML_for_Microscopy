"""M0 - carga de datos del reto 1.27 usando el cliente oficial (vendor/scoring_client.py)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "vendor"))

import numpy as np  # noqa: E402
import scoring_client as ch  # noqa: E402

DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "out")
DATASETS = ["afm_height", "pfm_amplitude", "topography", "kpfm", "stem"]
MASK_KINDS = ["scan_lines", "random_lines", "lakes", "blobs", "dropped_pixels", "cutoff"]


def load(dataset):
    """Devuelve ({id: {'masked','mask'}}, {id: entrada del manifest}). Descarga si falta."""
    return ch.get_data(dataset, DATA_DIR)


def known_image(entry):
    """Imagen con NaN en los huecos reales (copia)."""
    return np.array(entry["masked"], dtype=np.float64)


def kind_fractions(manifest):
    """{tipo de hueco: lista de fracciones faltantes reales} para imitar la distribucion real."""
    out = {}
    for e in manifest.values():
        out.setdefault(e["mask_kind"], []).append(float(e["missing_fraction"]))
    return out


def data_range(img):
    return float(np.nanmax(img) - np.nanmin(img))
