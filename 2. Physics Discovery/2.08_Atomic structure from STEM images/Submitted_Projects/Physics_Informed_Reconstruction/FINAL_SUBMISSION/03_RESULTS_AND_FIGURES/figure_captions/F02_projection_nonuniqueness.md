# F02_projection_nonuniqueness

Controlled synthetic test on a Training structure (sample 0, MoSSe). Three structures with different 3D geometry (B: material thickness scaled by 1.40; C: metal layer displaced 1.0 Å out of the mid-plane; Cartesian RMSD to A as shown) give pixel-identical images in the organisers' simulator, because it uses only projected x, y (∂I/∂z = 0 exactly). This is a strict non-identifiability of the simulator, not a statement about real STEM (where probe channelling and depth of focus can carry z information).

**Source data / provenance:** Training sample 0 (structures/train.jsonl); Final_Competition_Frozen/runtime/00_baseline/forward_model_jarvis.py render_A; cartesian.py score()
