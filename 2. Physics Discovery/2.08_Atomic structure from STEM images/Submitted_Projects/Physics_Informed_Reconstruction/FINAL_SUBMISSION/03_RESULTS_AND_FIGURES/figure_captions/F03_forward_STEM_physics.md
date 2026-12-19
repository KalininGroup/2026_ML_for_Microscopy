# F03_forward_STEM_physics

Forward model as implemented in the organisers' simulator (JARVIS STEMConv.simulate_surface, render_A defaults: p = 1.7, σ = 0.5 Å, γ = 0.5 Å, Lorentzian ratio 0.5, 0.05 Å/px). I(r) = Re IFFT[FFT(Σ_e Z_e^p D_e) · FFT(K)], with D_e the bilinear deposit of element e. Only x, y enter (∂I/∂z = 0). Because of duplicate-index assignment, same-element atoms in one column are counted once, whereas different elements add (verified: 3 stacked Mo give the same image as 1 Mo; Mo+S = Mo + S). The idealised additive column model ΣZ^p used in panel (b) is the physics approximation, not the exact simulator behaviour for same-element stacks. Our calibration on Training/Validation cells (p ≈ 1.7–1.8 nearly indistinguishable, 0.050 Å/px) is in forward_STEM_physics.md.

**Source data / provenance:** Final_Competition_Frozen/runtime/00_baseline/source/jarvis_core.py:195-312; forward_model_jarvis.py; _facts/forward_physics_and_inversion_facts.md; Training sample 0
