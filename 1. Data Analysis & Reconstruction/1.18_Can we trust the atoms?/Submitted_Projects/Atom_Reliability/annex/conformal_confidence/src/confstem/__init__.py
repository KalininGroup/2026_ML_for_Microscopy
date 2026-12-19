"""Confianza conformal selectiva para el reto 1.18 "Can we trust the atoms?".

Pipeline: panel de vistas -> features sin ground truth -> regresion logistica
(ajuste en escenas de desarrollo) -> control de riesgo conformal (garantia
P(fallo | aceptada) <= alfa con probabilidad >= 1-delta sobre el conjunto de
calibracion).
"""

__version__ = "0.1.0"
