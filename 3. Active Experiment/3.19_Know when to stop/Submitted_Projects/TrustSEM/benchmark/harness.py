#!/usr/bin/env python3
# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""COMMON test bench for candidates of challenge 3.19 "Know when to stop".

Same protocol for everyone (Claude Code, MiMo, ChatGPT, Claude API...):
  * validation leaving out ONE whole specimen (3 folds);
  * `fit` only sees training regions (VistaEntrenamiento blocks everything else);
  * `decidir` receives a Replay: it only sees what it asks for with replay.request(vista), with no labels
    and without the specimen name;
  * controls with the SAME number of high-dwell upgrades: training mean, always low,
    always high and random upgrade with 20 seeds;
  * --interno mode: scores only with TRAINING specimens (to choose without looking at the held-out evaluation).

Usage (from the project root):
  .venvs/sem319/bin/python benchmark/harness.py benchmark/candidates/claude_code.py --interno
  .venvs/sem319/bin/python benchmark/harness.py benchmark/candidates/claude_code.py   # held-out evaluation, ONCE at the end

Contract of a candidate (see benchmark/candidates/PLANTILLA.py):
  class Metodo:
      def fit(self, entrenamiento): ...
      def decidir(self, replay) -> dict(fraction=float in [0,1], accept=bool, risk=optional float)
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "repos" / "michack3-reliable-sem" / "src"))
from reliable_sem.core import Dataset, Replay, ThresholdModel  # noqa: E402

TOLERANCIA_PP = 5.0
SEMILLAS = range(20)
VISTAS = ("bse_low", "bse_high", "se_low", "se_high")


class VistaEntrenamiento:
    """Access to images and labels ONLY for the training regions."""

    def __init__(self, ds: Dataset, regiones):
        self._ds = ds
        self.regions = [dict(r) for r in regiones]
        self._ok = {r["roi"] for r in self.regions}
        # Extra data from the full dataset: ONLY from the training specimens of this fold.
        self.extra = None
        try:
            import extra_data
            if extra_data.disponible():
                self.extra = extra_data.DatosExtra({r["specimen"] for r in self.regions})
        except ImportError:
            pass

    def _revisar(self, roi):
        if roi not in self._ok:
            raise PermissionError(f"region outside the training set: {roi}")

    def image(self, roi, view):
        self._revisar(roi)
        return self._ds.image(roi, view)

    def label(self, roi):
        self._revisar(roi)
        return self._ds.label(roi)

    def especimenes(self):
        return sorted({r["specimen"] for r in self.regions})

    def pliegues_internos(self):
        """(specimen, internal_training, internal_validation) within the training set."""
        for s in self.especimenes():
            yield (s, [r for r in self.regions if r["specimen"] != s],
                   [r for r in self.regions if r["specimen"] == s])


def cargar_candidato(ruta: Path):
    spec = importlib.util.spec_from_file_location("candidato", ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Metodo


def region_anonima(region):
    return {"roi": "anon", "views": region["views"], "crop_yxhw": region["crop_yxhw"]}


def correr_candidato(Metodo, ds, entrenamiento, prueba):
    """Fits on `entrenamiento` and decides on `prueba`. Returns one row per region."""
    vista = VistaEntrenamiento(ds, entrenamiento)
    metodo = Metodo()
    metodo.fit(vista)
    filas = []
    for r in prueba:
        replay = Replay(region_anonima(r), lambda _roi, view, real=r["roi"]: ds.image(real, view))
        d = metodo.decidir(replay)
        fr = float(d["fraction"])
        if not (0.0 <= fr <= 1.0) or not np.isfinite(fr):
            raise ValueError("fraction outside [0,1]")
        verdad = float(ds.label(r["roi"]).mean())  # evaluator only, AFTER deciding
        filas.append({"specimen": r["specimen"], "roi": r["roi"], "fraction": fr, "verdad": verdad,
                      "error_pp": abs(fr - verdad) * 100, "accept": bool(d["accept"]),
                      "risk": float(d.get("risk", float("nan"))), "cost": replay.cost,
                      "vistas": ";".join(replay.requested)})
    return filas


def controles(ds, entrenamiento, prueba, k_mejoras, tipo_otsu="otsu"):
    """Controls on the same regions; the random upgrade uses k_mejoras upgrades to bse_high."""
    modelo = ThresholdModel(tipo_otsu).fit(entrenamiento, ds.image, ds.label)
    media = float(np.mean([ds.label(r["roi"]).mean() for r in entrenamiento]))
    pred = {v: [modelo.predict(ds.image(r["roi"], v), v).fraction for r in prueba] for v in ("bse_low", "bse_high")}
    verdad = np.array([ds.label(r["roi"]).mean() for r in prueba])
    out = {"training_mean": np.abs(media - verdad).mean() * 100,
           "always_low": np.abs(np.array(pred["bse_low"]) - verdad).mean() * 100,
           "always_high": np.abs(np.array(pred["bse_high"]) - verdad).mean() * 100}
    aleatorios = []
    for s in SEMILLAS:
        rng = np.random.default_rng(s)
        idx = set(rng.choice(len(prueba), size=min(k_mejoras, len(prueba)), replace=False).tolist())
        p = np.array([pred["bse_high"][i] if i in idx else pred["bse_low"][i] for i in range(len(prueba))])
        aleatorios.append(np.abs(p - verdad).mean() * 100)
    out["random_upgrade_media"] = float(np.mean(aleatorios))
    out["random_upgrade_sd"] = float(np.std(aleatorios))
    return out


def resumir(filas, tolerancia=TOLERANCIA_PP):
    por_esp = []
    for s in sorted({f["specimen"] for f in filas}):
        g = [f for f in filas if f["specimen"] == s]
        ac = [f for f in g if f["accept"]]
        por_esp.append({
            "specimen": s, "n": len(g), "cobertura": len(ac) / len(g),
            "mae_todas_pp": float(np.mean([f["error_pp"] for f in g])),
            "mae_aceptadas_pp": float(np.mean([f["error_pp"] for f in ac])) if ac else None,
            "paradas_erroneas_de_todas": sum(f["error_pp"] > tolerancia for f in ac) / len(g),
            "paradas_erroneas_de_aceptadas": (sum(f["error_pp"] > tolerancia for f in ac) / len(ac)) if ac else None,
            "coste_medio": float(np.mean([f["cost"] for f in g])),
            "mejoras_bse_high": sum("bse_high" in f["vistas"] for f in g)})

    def m(k):
        v = [p[k] for p in por_esp if p[k] is not None]
        return float(np.mean(v)) if v else None
    return {"por_espécimen": por_esp, **{k: m(k) for k in
            ("cobertura", "mae_todas_pp", "mae_aceptadas_pp", "paradas_erroneas_de_todas", "coste_medio")}}


def evaluar(Metodo, ds, interno: bool):
    filas, ctrl, total_k = [], [], 0
    for out, train, test in ds.folds():
        if interno:
            # ONLY training specimens: train on one and validate on the other.
            vista = VistaEntrenamiento(ds, train)
            for s, tr, va in vista.pliegues_internos():
                f = correr_candidato(Metodo, ds, tr, va)
                k = sum("bse_high" in x["vistas"] for x in f)
                ctrl.append(controles(ds, tr, va, k)); filas += f
        else:
            f = correr_candidato(Metodo, ds, train, test)
            k = sum("bse_high" in x["vistas"] for x in f)
            ctrl.append(controles(ds, train, test, k)); filas += f
    claves = ctrl[0].keys()
    return filas, {k: float(np.mean([c[k] for c in ctrl])) for k in claves}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidato", type=Path)
    ap.add_argument("--datos", type=Path, default=RAIZ / "repos/michack3-reliable-sem/data/processed")
    ap.add_argument("--interno", action="store_true", help="score only with training specimens (WITHOUT this flag the held-out evaluation is run: it was used once and must NOT be repeated)")
    ap.add_argument("--salida", type=Path, default=None)
    a = ap.parse_args(argv)
    ds = Dataset(a.datos)
    Metodo = cargar_candidato(a.candidato.resolve())
    filas, ctrl = evaluar(Metodo, ds, a.interno)
    res = resumir(filas)
    modo = "INTERNO (solo entrenamiento)" if a.interno else "EXTERNO (espécimen retenido: usar UNA vez al final)"
    print(f"== {a.candidato.name} | {modo}")
    mae_ac = res["mae_aceptadas_pp"]
    mae_ac_txt = "—" if mae_ac is None else f"{mae_ac:.2f}"
    print(f"candidato: MAE(todas)={res['mae_todas_pp']:.2f} pp | cobertura={res['cobertura']:.2f} | "
          f"MAE(aceptadas)={mae_ac_txt} pp | "
          f"paradas erróneas/todas={res['paradas_erroneas_de_todas']:.2f} | coste medio={res['coste_medio']:.0f}")
    print("controles (MAE, pp): " + " | ".join(f"{k}={v:.2f}" for k, v in ctrl.items()))
    for p in res["por_espécimen"]:
        print(f"  {p['specimen']:12s} n={p['n']} cobertura={p['cobertura']:.2f} MAE(todas)={p['mae_todas_pp']:.2f} "
              f"mejoras={p['mejoras_bse_high']}")
    if a.interno:  # reports only; does not change any result (see stop_signal.py)
        import stop_signal
        print(stop_signal.movimiento(filas))
        print(stop_signal.informe(filas))
    salida = (a.salida or (RAIZ / "benchmark" / "results" / (a.candidato.stem + ("_interno" if a.interno else "_externo")))).resolve()
    salida.mkdir(parents=True, exist_ok=True)
    with (salida / "filas.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)
    (salida / "resumen.json").write_text(json.dumps({"modo": modo, "candidato": res, "controles": ctrl}, indent=2, ensure_ascii=False))
    print("guardado en", salida.relative_to(RAIZ) if RAIZ in salida.parents else salida)
    # Log of attempts (written by the bench, not by the models): makes it possible to verify the maximum of 5.
    import datetime
    reg = RAIZ / "benchmark" / "results" / "intentos.log"
    reg.parent.mkdir(parents=True, exist_ok=True)
    with reg.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.datetime.now().isoformat(timespec='seconds')}\t{a.candidato.resolve().relative_to(RAIZ) if RAIZ in a.candidato.resolve().parents else a.candidato}\t{'interno' if a.interno else 'EXTERNO'}\tMAE={res['mae_todas_pp']:.2f}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
