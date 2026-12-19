"""Control de riesgo conformal (selective prediction con garantias).

Objetivo: elegir un umbral sobre la puntuacion de confianza s.t. la tasa
de fallo entre las imagenes ACEPTADAS se cumpla P(fallo | aceptada) <= alfa
con probabilidad >= 1 - delta sobre el conjunto de calibracion.

Metodo en dos cortes (split risk control), el estandar de la linea:
  1. `select_threshold` en VALIDACION (conjunto independiente): el umbral
     mas laxo con riesgo empirico <= alfa.
  2. `certify_threshold` en CALIBRACION (independiente de la seleccion):
     intervalo binomial exacto de Clopper-Pearson a nivel delta. La
     seleccion sobre otros datos no toca esta garantia.

`risk_control_threshold` (bonferroni sobre todos los umbrales) queda como
alternativa conservadora de un solo corte.

Tambien contiene split-conformal clasico (cuantiles) por si se quiere
calibrar la confianza como probabilidad.
"""

import numpy as np
from scipy.stats import beta


def clopper_pearson_upper(k, n, delta):
    """Cota superior exacta (1-delta) de la proporcion de fallos con k fallos de n."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta.ppf(1.0 - delta, k + 1, n - k))


def select_threshold(scores, failures, alpha, min_accept_frac=0.1):
    """Selecciona umbral en un conjunto de SELECCION (validacion).

    El umbral mas laxo (maxima cobertura) con riesgo empirico <= alpha y
    cobertura >= min_accept_frac. Devuelve threshold o None.
    """
    scores = np.asarray(scores, float)
    failures = np.asarray(failures, bool)
    n = len(scores)
    if n == 0:
        return None
    for thr in np.unique(scores):  # ascendente = cobertura descendente
        accepted = scores >= thr
        n_acc = int(accepted.sum())
        if n_acc < max(1, int(np.ceil(min_accept_frac * n))):
            break
        if failures[accepted].mean() <= alpha:
            return float(thr)
    return None


def certify_threshold(threshold, scores, failures, alpha, delta=0.05):
    """Certifica un umbral fijo en un conjunto de CALIBRACION independiente.

    Intervalo binomial exacto de Clopper-Pearson: con probabilidad >= 1-delta,
    el riesgo real entre las aceptadas no supera el cota superior devuelta.
    Cumple la garantia si guaranteed_risk_upper <= alpha.
    """
    scores = np.asarray(scores, float)
    failures = np.asarray(failures, bool)
    if threshold is None:
        return {
            "threshold": None,
            "accepted": 0,
            "empirical_risk": None,
            "guaranteed_risk_upper": None,
            "guaranteed": False,
            "note": "sin umbral seleccionable en validacion",
        }
    accepted = scores >= threshold
    n_acc = int(accepted.sum())
    if n_acc == 0:
        return {
            "threshold": float(threshold),
            "accepted": 0,
            "empirical_risk": None,
            "guaranteed_risk_upper": 1.0,
            "guaranteed": False,
            "note": "ninguna imagen aceptada en calibracion",
        }
    k = int(failures[accepted].sum())
    upper = clopper_pearson_upper(k, n_acc, delta)
    return {
        "threshold": float(threshold),
        "accepted": n_acc,
        "empirical_risk": k / n_acc,
        "guaranteed_risk_upper": float(upper),
        "guaranteed": bool(upper <= alpha),
        "n_calib": int(len(scores)),
        "k_failures": k,
    }


def split_risk_control(
    sel_scores,
    sel_failures,
    cal_scores,
    cal_failures,
    alpha,
    delta=0.05,
    min_accept_frac=0.1,
):
    """Riesgo conformal en dos cortes (seleccion en validacion, garantia en cal).

    El umbral se escoge SOLO con datos de seleccion (validacion): el umbral
    de maxima cobertura con riesgo empirico <= alpha y cobertura suficiente
    tambien en calibracion (la cobertura usa solo scores, no etiquetas, por lo
    que no toca la validez de la certificacion).

    La certificacion usa Clopper-Pearson a nivel delta completo sobre el corte
    de calibracion: con probabilidad >= 1-delta, P(fallo | aceptada) <= alpha.
    """
    sel_scores = np.asarray(sel_scores, float)
    sel_failures = np.asarray(sel_failures, bool)
    cal_scores = np.asarray(cal_scores, float)
    cal_failures = np.asarray(cal_failures, bool)
    n_cal = len(cal_scores)
    min_acc = max(1, int(np.ceil(min_accept_frac * n_cal)))

    chosen = None
    for thr in np.unique(sel_scores):  # ascendente => cobertura descendente
        sel_acc = sel_scores >= thr
        n_sel_acc = int(sel_acc.sum())
        if n_sel_acc == 0:
            break
        # Regla conservadora en seleccion: la cota superior del riesgo en
        # validacion debe ser <= alfa. Deja margen para que la certificacion
        # en calibracion pase sin quedarse justo en el borde de alfa.
        k_sel = int(sel_failures[sel_acc].sum())
        if clopper_pearson_upper(k_sel, n_sel_acc, delta) > alpha:
            continue  # seguimos buscando umbrales mas estrictos
        cal_acc = cal_scores >= thr
        if int(cal_acc.sum()) < min_acc:
            continue  # cobertura insuficiente en calibracion (scores solamente)
        chosen = thr
        break

    if chosen is None:
        return {
            "threshold": None,
            "accepted": 0,
            "empirical_risk": None,
            "guaranteed_risk_upper": None,
            "guaranteed": False,
            "note": "ningun umbral de validacion cumple riesgo y cobertura",
            "n_calib": n_cal,
        }

    accepted = cal_scores >= chosen
    n_acc = int(accepted.sum())
    k = int(cal_failures[accepted].sum())
    upper = clopper_pearson_upper(k, n_acc, delta)
    return {
        "threshold": float(chosen),
        "accepted": n_acc,
        "empirical_risk": k / n_acc,
        "guaranteed_risk_upper": float(upper),
        "guaranteed": bool(upper <= alpha),
        "n_calib": n_cal,
        "k_failures": k,
        "selection_risk_val": float(sel_failures[sel_scores >= chosen].mean()),
        "n_selection": int(len(sel_scores)),
        "note": None if upper <= alpha else "certificacion fallida: cobertura/riesgo insuficientes en calibracion",
    }


def risk_control_threshold(scores, failures, alphas, delta=0.05, min_accept_frac=0.1):
    """Elige umbral de confianza con garantia de riesgo.

    Parametros
    ----------
    scores : array - puntuacion de confianza por imagen (mayor = mejor)
    failures : array bool - 1 si la imagen es fallida (F1 < umbral)
    alphas : lista de niveles de riesgo aceptado (p.ej. [0.1, 0.2])
    delta : riesgo de violar la garantia
    min_accept_frac : fraccion minima de imagenes aceptadas para considerar
                      un umbral (si no, el umbral trivial acepta casi nada)

    Devuelve dict por alfa con:
      threshold, accepted, empirical_risk, guaranteed_risk_upper, n_accept
    """
    scores = np.asarray(scores, dtype=float)
    failures = np.asarray(failures, dtype=bool)
    if scores.shape != failures.shape:
        raise ValueError("scores y failures deben tener la misma forma")
    n = len(scores)
    if n == 0:
        raise ValueError("calibracion vacia")

    # Umbrales candidatos: cuantiles de los scores (n probar = n).
    candidates = np.unique(scores)
    n_thr = len(candidates)
    # Bonferroni sobre el barrido de umbrales.
    delta_per = delta / max(n_thr, 1)

    results = {}
    for alpha in alphas:
        best = None
        for thr in candidates:
            accepted = scores >= thr
            n_acc = int(accepted.sum())
            if n_acc < max(1, int(np.ceil(min_accept_frac * n))):
                # Aceptar menos de min_accept_frac no es util para el reto.
                # Como los umbrales estan ordenados, podemos parar.
                break
            k = int(failures[accepted].sum())
            upper = clopper_pearson_upper(k, n_acc, delta_per)
            if upper <= alpha:
                # Umbral mas alto = mas selectivo; preferimos el que acepta
                # mas imagenes con garantia (el primer umbral que cumple
                # recorriendo de menor a mayor aceptacion).
                if best is None:
                    best = (thr, n_acc, k, upper)
        if best is None:
            results[float(alpha)] = {
                "threshold": None,
                "accepted": 0,
                "empirical_risk": None,
                "guaranteed_risk_upper": None,
                "note": "ningun umbral cumple la garantia con la cobertura minima",
            }
        else:
            thr, n_acc, k, upper = best
            results[float(alpha)] = {
                "threshold": float(thr),
                "accepted": n_acc,
                "empirical_risk": k / n_acc,
                "guaranteed_risk_upper": float(upper),
                "n_calib": n,
            }
    return results


def split_conformal_quantile(nonconformity, delta=0.05):
    """Cuantil conformal (1-delta)(1+1/n) de la no-conformidad.

    Devuelve el umbral a partir del cual una imagen se considera no-conforme.
    """
    a = np.sort(np.asarray(nonconformity, dtype=float))
    n = len(a)
    if n == 0:
        raise ValueError("vacio")
    q_level = min(1.0, (1.0 - delta) * (1.0 + 1.0 / n))
    return float(a[min(int(np.ceil(q_level * n)) - 1, n - 1)])


def risk_coverage_curve(scores, failures):
    """Curva riesgo-cobertura ordenando por confianza descendente.

    Devuelve (coverages, risks): para cada fraccion aceptada (1..n)/n,
    la tasa de fallo acumulada entre las aceptadas.
    """
    scores = np.asarray(scores, dtype=float)
    failures = np.asarray(failures, dtype=bool)
    order = np.argsort(-scores)
    fails = failures[order]
    n = len(fails)
    cum = np.cumsum(fails)
    coverages = np.arange(1, n + 1) / n
    risks = cum / np.arange(1, n + 1)
    return coverages, risks
