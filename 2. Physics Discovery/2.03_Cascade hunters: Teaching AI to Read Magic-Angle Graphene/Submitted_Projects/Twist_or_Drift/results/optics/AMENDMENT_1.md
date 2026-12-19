# Amendment 1 to PREREG_OPTICS (written while the Hu reflectance matrix was still unread)

Found by the synthetic self-tests (`scripts/optics_selftest.py`), before any measured optical value was opened.
The registered protocol is unchanged; the points below make it stricter or more precise. None can help the hypothesis.

1. **Significance of a maximum (stricter).** The registered rule "prominence ≥ 3 × standard error of the smoothed
   curve" compares a maximum taken over a whole window with a pointwise error. On pure gate-correlated noise it
   labels 16 of 180 windows *valid* (more if *ambiguous* is counted). Every landmark M therefore also carries
   `p_null`: the fraction of 2000 pure-noise traces (same samples, scatter from pseudo-residuals, same binomial gate
   correlation, same smoother; seed 20261903) whose window prominence reaches the observed one. For the verdict a
   landmark must pass the registered rule **and** have p_null < 0.01. On the same pure-noise windows this combined
   rule fires 7 of 180 times (3.9 %, above its nominal 1 %: it is a screen, not an exact test). The null with the
   measured noise of the real map (injection I2) remains the reference for the false-positive rate.
2. **Control C2 is exact only to first order.** A jump at an integer on a locally symmetric background keeps its
   steepest rise at the integer for any symmetric broadening of width w. If the linear decay (length L) starts at
   the jump, the steepest rise moves by −w²/L (towards neutrality): −0.001, −0.005, −0.018 for w = 0.03, 0.06, 0.12
   with L = 0.8. C2 stays as registered; this bias is quoted with its result.
3. **Clarification of tracker A.** "First differences of unsmoothed-across-gate D" means differences between
   adjacent gates (the curve is smooth along energy by construction, so differences along energy carry no noise
   estimate).
4. **Implementation details of tracker B.** A gate is untracked if the best normalised correlation is below 0.5
   or the best lag sits at the ±8 meV bound; the 3 meV running-median rule applies as for tracker A.
