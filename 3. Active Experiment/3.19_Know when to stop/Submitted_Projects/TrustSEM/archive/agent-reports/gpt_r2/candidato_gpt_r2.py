"""F: estimador B de MiMo contraído hacia la media de entrenamiento."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_ruta = Path(__file__).resolve().parents[1] / 'mimo' / 'candidato_mimo.py'
_spec = spec_from_file_location('mimo_r1', _ruta)
B = module_from_spec(_spec)
_spec.loader.exec_module(B)

VISTA = 'bse_high'
PESOS = np.array([0.5, 0.25, 0.75, 0., 1.])  # desempate: primero el centro


def _ajustar(datos, regiones):
    # B itera solo sobre estas regiones; sustituimos su canal fijo por VISTA.
    modelo = B.Metodo()
    modelo.fit(SimpleNamespace(regions=regiones, label=datos.label,
                               image=lambda roi, canal: datos.image(roi, VISTA)))
    media = np.mean([datos.label(r['roi']).mean() for r in regiones])
    return modelo, float(media)


def _estimar(modelo, imagen):
    obs = SimpleNamespace(image=imagen)
    return modelo.decidir(SimpleNamespace(request=lambda canal: obs))


def _peso(datos):
    errores = []
    for _, tr, va in datos.pliegues_internos():
        if not tr:
            return 0.5  # un solo espécimen: sin cross-fit posible
        modelo, media = _ajustar(datos, tr)
        pliegue = []
        for r in va:
            roi = r['roi']
            b = _estimar(modelo, datos.image(roi, VISTA))['fraction']
            pred = (1 - PESOS) * media + PESOS * b
            pliegue.append(np.abs(pred - datos.label(roi).mean()))
        errores.append(np.mean(pliegue, axis=0))
    return float(PESOS[np.argmin(np.mean(errores, axis=0))])


class Metodo:
    def fit(self, entrenamiento):
        self.peso = _peso(entrenamiento)
        self.modelo, self.media = _ajustar(entrenamiento, entrenamiento.regions)

    def decidir(self, replay):
        d = _estimar(self.modelo, replay.request(VISTA).image)
        d['fraction'] = (1 - self.peso) * self.media + self.peso * d['fraction']
        return d  # conserva la ambigüedad descriptiva y cobertura completa de B
