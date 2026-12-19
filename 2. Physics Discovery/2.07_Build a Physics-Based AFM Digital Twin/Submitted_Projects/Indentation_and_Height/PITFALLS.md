# Pitfalls and Executable Pre-Checks · Project 2.7 AFM Digital Twin

Observed instrument/analysis failure modes in the simulated AFM experiments and the concrete checks required to catch them before interpreting apparent depressions as sample topography.

1. **Single-load topography confusion (indentation mimics a geometric pit).**
   - *Observed failure:* At $1\text{ nN}$ contact load, the flat $0.1\text{ GPa}$ soft inclusion appears $0.967\text{ nm}$ deep while the true $1.000\text{ nm}$ pit appears $1.000\text{ nm}$ deep ($0.033\text{ nm}$ separation).
   - *Executable check:* Re-scan the same line at $0.125\text{ nN}$ (`demo.py` / `verify.py`). Elastic indentation shrinks fourfold ($0.967 \to 0.242\text{ nm}$) while the true recess remains $1.000\text{ nm}$.

2. **Feedback lag and tip detachment at short dwell times.**
   - *Observed failure:* At 1 update/pixel ($12.5\,\mu\text{s}$), forward and reverse $1\text{ nN}$ scans disagree by the full $1.00\text{ nm}$ pit depth at the step edge, and the tip loses contact for 12 consecutive pixels ($480\text{–}535\text{ nm}$) at $0.125\text{ nN}$ (max height error $1,041\text{ pm}$).
   - *Executable check:* Compare forward and reverse scanner traces and verify non-zero final-period mean contact force across every pixel before running zero-load extrapolation.

3. **Unmodeled tip–sample adhesion breaks zero-load extrapolation silently.**
   - *Observed failure:* Adding $0.25\text{ nN}$ constant attraction shifts the effective load to $F + F_{\text{adh}}$. Zero-load extrapolation using only commanded $F$ leaves a $0.297\text{ nm}$ false depression ($378\text{ pm}$ max error), even though the $0.5\text{ nN}$ prediction residual is only $23.4\text{ pm}$.
   - *Executable check:* Run an independent intermediate-load scan (`verify.py` at $0.5\text{ nN}$) to flag non-Hertzian disagreement, and pair with independent pull-off adhesion (force–distance) measurements on physical instruments before trusting extrapolated intercepts.

4. **Tapping-mode compliance depression.**
   - *Observed failure:* In tapping mode at $3.20\text{ nm}$ settled amplitude, the flush soft patch still appears $1.58\text{ nm}$ deep, accompanied by a drive-phase shift from $55.48^\circ$ (stiff rim) to $54.34^\circ$ (soft patch).
   - *Executable check:* Inspect phase-lag contrast alongside topography before interpreting nanometer-scale depressions as geometric height changes.

5. **Fixed-step integrator stiffness breakdown.**
   - *Observed failure risk:* A fixed RK4 substep count (`96` substeps/period) can lose accuracy if users pass substantially stiffer contacts or aggressive PID gains.
   - *Executable check:* Run `python demo.py --out replay/fine --steps 192 && python verify.py replay/fine` after modifying stiffness or gains (verified $<0.01\text{ pm}$ drift on the nominal experiment).
