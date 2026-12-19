# Independent check of the patched tapping kernel (written BEFORE the first run)

Reference: scipy `solve_ivp`, DOP853, rtol = atol = 1e-12, force law written again from the equations in the
README (not from the C file), integration stopped at the event g = a0 and restarted on the other side.
Same start state, same settle time (ceil(10 tau_amp / T) periods), then 40 periods measured. Kernel: patched C kernel,
`dt_per_period = 256`, called through `tapping.steady`.

Cases (3 conservative, 1 viscous, all started from the default free-oscillation state):
 C1 T3 conservative: Cantilever() k=3 f0=70 Q=120 A0=20, Tip() R=10 H=0.07 a0=0.3, E*=1 GPa, eta=0, zc=12
 C2 T3 conservative deeper: same, zc=8
 C3 stiff SiO2: k=40 f0=350 Q=400 A0=30, R=20 H=0.064 a0=0.165, E*=49 GPa, eta=0, zc=20
 V1 T3 viscous: as C1 but eta=0.02, zc=12

Agreement limits (decided now; stop and report if any is exceeded):
- amplitude: relative difference <= 5e-4
- phase: <= 0.05 degrees
- peak force: kernel value vs reference sampled on the kernel's own 256-per-period time grid: relative <= 1e-3;
  kernel value vs the true (continuous) peak of the reference: relative <= 2e-2 (sampling at 256 steps can miss the top)
- dissipated energy per cycle, conservative cases: |E_dis(kernel) - E_dis(reference)| <= 1e-4 nN nm
  (the reference itself should be below 1e-6; if not, the reference is not trusted)
- dissipated energy, viscous case: relative difference <= 1e-2
- also reported, no limit: minimum gap, number of contact entries per cycle.
If the cases land on a different branch (amplitude differs by more than 1 %), the case is reported as not comparable and replaced by a
neighbouring zc, not counted as agreement.
