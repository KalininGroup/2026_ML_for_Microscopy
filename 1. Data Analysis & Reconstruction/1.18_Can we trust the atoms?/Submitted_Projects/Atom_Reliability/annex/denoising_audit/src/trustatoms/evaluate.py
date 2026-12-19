"""Inferencia y comparacion de metodos sobre la escalera de ruido.

Extraido de ``notebooks/01_denoising_y_auditoria.ipynb`` (celda 39).
Correcciones respecto al cuaderno (ver README, seccion "Known issues"):

1. La celda original evaluaba el ResUNet con ``nafnet_model`` (mismo modelo
   dos veces), por eso sus cifras salian identicas a NAFNet. Aqui cada metodo
   recibe su propio modelo.
2. El cuaderno usaba ``threshold=0.30`` para las redes y ``0.25`` para
   raw/Gaussian, contraviniendo ``docs/evaluation.md`` (mismo buscador para
   todos). Aqui el umbral es comun por defecto (0.25) y parametrizable.
"""

import numpy as np
import torch

from atoms_challenge.baseline import predict
from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.metrics import localization_metrics, pooled


def normalize_percentile(image):
    """Percentil 1-99 (reimportado del cuaderno para uso independiente)."""
    from .dataset import normalize_percentile as _np

    return _np(image)


@torch.no_grad()
def model_predict(image, model, device, min_distance=4, threshold=0.25, sigma=0.0):
    """Denoise con ``model`` + buscador oficial ``predict``.

    ``sigma=0.0`` porque la red ya quito el ruido.
    """
    model.eval()
    norm_img = normalize_percentile(np.asarray(image, dtype=np.float32))
    inp = torch.from_numpy(norm_img).unsqueeze(0).unsqueeze(0).to(device)
    denoised = model(inp).squeeze().cpu().numpy()

    res = predict(denoised, sigma=sigma, min_distance=min_distance, threshold=threshold)
    res["denoised"] = denoised
    return res


def compare_methods(dataset_dir, models, *, split="test", min_distance=4, threshold=0.25):
    """Compara raw / gaussian / cada modelo sobre un split completo.

    Parameters
    ----------
    dataset_dir : str | Path
        Directorio con ``manifest.csv`` e ``images/``.
    models : dict[str, torch.nn.Module]
        Por ejemplo ``{"nafunet": nafnet, "resunet": unet}``. Puede ser vacio
        para quedarse con los dos metodos del starter.
    Returns
    -------
    dict[str, dict]
        ``pooled`` por metodo (tp/fp/fn/precision/recall/f1/mean_error_px).
    """
    from pathlib import Path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = read_manifest(Path(dataset_dir), split=split)
    results_by_method = {"raw": [], "gaussian": []}
    for name in models:
        results_by_method[name] = []

    for row in rows:
        image, truth_xy = read_sample(Path(dataset_dir), row)
        r_raw = predict(image, sigma=0.0, min_distance=min_distance, threshold=threshold)
        r_gau = predict(image, sigma=1.0, min_distance=min_distance, threshold=threshold)
        results_by_method["raw"].append(localization_metrics(r_raw["xy"], truth_xy))
        results_by_method["gaussian"].append(localization_metrics(r_gau["xy"], truth_xy))

        for name, model in models.items():
            r = model_predict(image, model, device, min_distance=min_distance, threshold=threshold)
            results_by_method[name].append(localization_metrics(r["xy"], truth_xy))

    return {name: pooled(rows_m) for name, rows_m in results_by_method.items()}
