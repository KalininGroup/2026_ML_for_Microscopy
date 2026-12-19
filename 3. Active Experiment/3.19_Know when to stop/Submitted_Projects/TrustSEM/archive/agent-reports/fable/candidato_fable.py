"""Candidato C (Fable): contracción hacia la media de entrenamiento + parada secuencial explícita.

Estimador (por vista BSE):   fracción = m + w · (f_otsu − m)
  m = media de la fracción verdadera en entrenamiento
  w = peso en [0,1] elegido por mínimos cuadrados con cross-fit (w=0 → media; w=1 → Otsu puro).
      Si Otsu está sesgado o no informa, el propio cross-fit lleva w hacia 0.
Riesgo (error absoluto esperado, en fracción):
  riesgo² = suelo² + ((1−w)·(f_otsu − m))² + (w·sens)²,   suelo = s·sqrt(1+1/n)
  s = RMSE de los residuos cross-fit; sens = semirrango de la fracción al mover el umbral ±0,04.
  El 2.º término: cuanto más lejos queda la imagen de la media, más sesgo puede meter la contracción.
Regla de parada:
  1. pedir bse_low; si riesgo ≤ TOL → parar y aceptar.
  2. prever el riesgo con bse_high usando f_otsu de la vista barata como sustituto:
     previsto² = suelo_high² + ((1−w_high)·(f_low − m))². Si previsto > TOL o no mejora el riesgo
     actual, la vista cara no puede certificar → parar y NO aceptar (sin pagarla).
  3. si no, pedir bse_high, recalcular con su propio modelo; aceptar solo si riesgo ≤ TOL.
Las vistas SE no se usan (el diagnóstico público las da como mucho peores).

Cross-fit: grupos = especímenes si hay ≥2 en entrenamiento; si solo hay uno (modo --interno del banco),
grupos = regiones de ese espécimen. En ese caso w y s NO miden la transferencia entre especímenes
(s es optimista). Todo (polaridad, m, w, s) sale solo de `entrenamiento`. TOL = tolerancia del reto.
"""
import numpy as np
from reliable_sem.core import normalize, otsu, iou

TOL = 0.05          # tolerancia del reto (5 pp), fijada a priori
DELTA = 0.04        # desplazamiento del umbral para la sensibilidad (igual que el starter)
VISTAS = ("bse_low", "bse_high")
DEBUG = False


def _rasgos(imagen):
    """Fracción por encima de Otsu y semirrango de sensibilidad al umbral (sin etiquetas)."""
    a = normalize(imagen)
    t = otsu(a)
    f = float((a > t).mean())
    sens = 0.5 * abs(float((a > t - DELTA).mean()) - float((a > t + DELTA).mean()))
    return a, t, f, sens


class Metodo:
    def fit(self, entrenamiento):
        regs = entrenamiento.regions
        y = np.array([float(entrenamiento.label(r["roi"]).mean()) for r in regs])
        esp = [r["specimen"] for r in regs]
        self.por_especimen = len(set(esp)) >= 2
        grupos = np.array(esp if self.por_especimen else [r["roi"] for r in regs])
        self.n = len(regs)
        self.m = float(y.mean())
        self.modelo = {}
        for v in VISTAS:
            fb, iou_b, iou_d = [], [], []
            for r in regs:
                a, t, f, _ = _rasgos(entrenamiento.image(r["roi"], v))
                mask = entrenamiento.label(r["roi"])
                fb.append(f)
                iou_b.append(iou(a > t, mask))
                iou_d.append(iou(~(a > t), mask))
            fb, iou_b, iou_d = map(np.array, (fb, iou_b, iou_d))

            def fracs(idx):
                """Polaridad elegida solo con las regiones idx; devuelve (claro?, fracciones de todas)."""
                claro = iou_b[idx].mean() >= iou_d[idx].mean()
                return claro, (fb if claro else 1.0 - fb)

            aa, bb = [], []
            for g in sorted(set(grupos)):
                tr, va = grupos != g, grupos == g
                _, f = fracs(tr)
                aa.append(f[va] - y[tr].mean())
                bb.append(y[va] - y[tr].mean())
            aa, bb = np.concatenate(aa), np.concatenate(bb)
            w = float(np.clip((aa * bb).sum() / max((aa * aa).sum(), 1e-12), 0.0, 1.0))
            s = float(np.sqrt(np.mean((bb - w * aa) ** 2)))
            claro, _ = fracs(np.ones(self.n, bool))
            self.modelo[v] = {"claro": bool(claro), "w": w, "s": s,
                              "suelo": s * float(np.sqrt(1 + 1 / self.n))}
        if DEBUG:
            print("fit:", "por_especimen" if self.por_especimen else "por_region", f"m={self.m:.3f}",
                  {v: {k: round(x, 3) if isinstance(x, float) else x for k, x in p.items()}
                   for v, p in self.modelo.items()})

    def _estimar(self, imagen, vista):
        p = self.modelo[vista]
        _, _, f, sens = _rasgos(imagen)
        if not p["claro"]:
            f = 1.0 - f
        d = f - self.m
        frac = float(np.clip(self.m + p["w"] * d, 0.0, 1.0))
        riesgo = float(np.sqrt(p["suelo"] ** 2 + ((1 - p["w"]) * d) ** 2 + (p["w"] * sens) ** 2))
        return frac, riesgo, d

    def decidir(self, replay):
        frac, riesgo, d = self._estimar(replay.request("bse_low").image, "bse_low")
        if riesgo <= TOL:
            return {"fraction": frac, "accept": True, "risk": riesgo}
        alto = self.modelo["bse_high"]
        previsto = float(np.sqrt(alto["suelo"] ** 2 + ((1 - alto["w"]) * d) ** 2))
        if previsto > TOL or previsto >= riesgo:
            return {"fraction": frac, "accept": False, "risk": riesgo}  # la vista cara no puede certificar
        frac, riesgo, _ = self._estimar(replay.request("bse_high").image, "bse_high")
        return {"fraction": frac, "accept": riesgo <= TOL, "risk": riesgo}
