# Independent check of the tapping kernel (energy fix)

SIMULATION ONLY. After the kernel was changed to split each time step at the contact point (g = a0) and to take the work from the RK4 stages, the result was checked against a separate integration: scipy `solve_ivp` (DOP853, rtol = atol = 1e-12) with the force law written again from the equations and the integration restarted at g = a0.

- `PREDECLARED.md` — cases and agreement limits, written **before the first run**. It was not edited afterwards.
- `ref_tapping.py` — the scipy reference. `run_check.py` — runs the four cases and the stiff case at three step sizes, writes `results.json` and `report.txt` (about 30 s).
- `output_first_run.txt` — the first run as it came out.

**Result: 3 of 4 cases within the limits written beforehand.** The two T3 conservative cases and the viscous case agree (amplitude within 1e-6, phase within 1e-3 degrees, peak force on the same time grid within 2e-5, conservative energy per cycle below 4e-6 nN nm against 1e-8 for the reference, viscous energy within 0.1 %). The stiff SiO2 case (E* 49 GPa, k 40 N/m, Q 400) **missed our own energy limit of 1e-4 nN nm**: the kernel gives -3.6e-4 nN nm per cycle at 256 steps against -5e-9 for the reference. That is below the 1e-3 limit of the written check list, and amplitude, phase and peak force agree there. The limit was not moved. For stiff samples use a smaller time step: the residual falls to -9.0e-5 at 512 steps (within 1e-4) and -1.7e-5 at 1024 steps.
