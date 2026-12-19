# HMM gaussiano libre + BIC (reto 2.11)

Requisitos: Python 3.10+ con numpy, pandas, scipy, pyarrow y scikit-learn.
`bdhmm.py` (forward-backward vectorizado) debe quedar en la misma carpeta que `hmm_libre_bic.py`.

Ejemplos (cambie la ruta por la de su carpeta `public`):

    python hmm_libre_bic.py C:/ruta/public salida --sets examples_bonds --K 1-8 --trans both
    python hmm_libre_bic.py C:/ruta/public salida --sets data --movies JIJHW7,HD3IF3 --K 1-8 --trans bd --save-labels

Opciones: --trans bd (solo saltos j→j±1) | full (libres) | both; --K 1-8; --save-labels;
--alpha 0.9 --nmax 6 (nombrar estados con la ley D(k) = D1·k^-alpha); --n-iter 100.

Archivos resultados_*.csv: lo que dio este script en examples_bonds (K = 1–8, vecinas y libres)
y en 8 videos de data con N conocido (C01, C03, C04 y C14).
Detalle e interpretación: Reto_2.11_analisis_completo.md, sección 6.
