# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Access to the OTHER conditions of the full dataset (777 images, 4 microscopes, 3 voltages),
read directly from the ZIP, with an anti-leakage guard:

  * Only images from the ALLOWED SPECIMENS are exposed (the training specimens of that fold).
  * Any image from another specimen raises PermissionError (also when requested by its id).
  * The held-out specimen is NEVER exposed, under any condition (microscope, voltage, magnification).

Usage (the bench creates it; candidates receive it as `entrenamiento.extra`, or None if there is no ZIP):
    for fila in entrenamiento.extra.filas(detector="BSE"):   # dicts: id, sample, sem, voltage, mag, detector, dwell, ...
        img, mascara = entrenamiento.extra.cargar(fila["id"], lado=1024)   # uint8 (h,w), bool (h,w)
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
ZIP = RAIZ / "repos/michack3-reliable-sem/data/full/HCCI_Dataset.zip"
CARPETA = RAIZ / "repos/michack3-reliable-sem/data/full/HCCI_Dataset"  # ZIP already unpacked
XLSX = RAIZ / "repos/michack3-reliable-sem/data/raw/Metadata_All_Samples.xlsx"
CARBURO_RGB = (255, 0, 255)  # "EutecticCarbides_all" according to the dataset's Classes.txt


def disponible() -> bool:
    """True if the ZIP or the unpacked folder of the full dataset is present."""
    return ZIP.exists() or (CARPETA / "Images").is_dir()


class _Lector:
    """Reads `Images/..` and `Masks/..` from the ZIP if it exists; otherwise from the unpacked folder."""

    def __init__(self, zip_path: Path):
        self._z = zipfile.ZipFile(zip_path) if Path(zip_path).exists() else None
        if self._z is None and not (CARPETA / "Images").is_dir():
            raise FileNotFoundError("ni ZIP ni carpeta HCCI_Dataset: ver notas/DATASET-COMPLETO.md")

    def read(self, rel: str) -> bytes:
        return self._z.read(rel) if self._z is not None else (CARPETA / rel).read_bytes()


def _leer_meta(xlsx: Path):
    import openpyxl
    wb = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)
    filas = list(wb.worksheets[0].iter_rows(values_only=True))
    cab = filas[0]
    out = []
    for r in filas[1:]:
        if r[0] is None:
            continue
        d = dict(zip(cab, r))
        out.append({"id": str(int(float(d["File Name"]))), "sample": d["Sample"], "sem": d["SEM"],
                    "detector": d["Detector"], "voltage": int(float(d["Voltage"])),
                    "mag": int(float(d["Magnification"])), "dwell": d["Dwell Time cat"],
                    "kind": d["Kind"], "etching": d["Etching"]})
    return out


class DatosExtra:
    def __init__(self, permitidos, zip_path: Path = ZIP, xlsx: Path = XLSX):
        self.permitidos = set(permitidos)
        self._filas = [f for f in _leer_meta(xlsx) if f["sample"] in self.permitidos]
        self._por_id = {f["id"]: f for f in self._filas}
        self._z = _Lector(zip_path)

    def filas(self, detector=None, dwell=None):
        return [dict(f) for f in self._filas
                if detector in (None, f["detector"]) and dwell in (None, f["dwell"])]

    def cargar(self, id_, lado=1024):
        fila = self._por_id.get(str(id_))
        if fila is None:
            raise PermissionError(f"imagen {id_} fuera de los especímenes permitidos {sorted(self.permitidos)}")
        with Image.open(io.BytesIO(self._z.read(f"Images/{id_}.png"))) as im:
            img = np.asarray(im.convert("RGB"))[..., 0]
        with Image.open(io.BytesIO(self._z.read(f"Masks/{id_}_Mask.png"))) as im:
            rgb = np.asarray(im.convert("RGB"))
        if img.shape != rgb.shape[:2]:
            raise ValueError(f"imagen y máscara de distinto tamaño en {id_}")
        mascara = np.all(rgb == CARBURO_RGB, axis=-1)
        h, w = img.shape
        sh, sw = min(lado, h), min(lado, w)
        t, l = (h - sh) // 2, (w - sw) // 2
        return img[t:t + sh, l:l + sw], mascara[t:t + sh, l:l + sw]
