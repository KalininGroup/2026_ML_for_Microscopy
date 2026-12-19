# s2_bottom_up

S2 on tin balls (S2-a, S2-b): find the substrate, correct the astigmatism, then record only the full frames the
surface needs. Classical image processing, no learning, SmartSEM calls only.

1. Substrate: nine small frames (512 x 384), 3 um apart. About 4 s of instrument time.
2. Astigmatism: a focus sweep on medium frames (1024 x 768) gives the two line foci. Both stigmators are set in one
   step from the measured vector; a shorter sweep checks it. About 16 s, plus 8 s per correction.
3. Full frames on a lattice from the bottom upward: bottom, one below, two above, more while detail still gets
   sharper or a detected ball is taller than the stack. Usually 4 frames, about 22 s.
4. Height: substrate plane plus one sphere per ball. Large balls from their textureless interior and silhouette,
   small ones as bright discs in the substrate frame, border-cut ones from the visible arc.

Silk paper (S2-c, S2-d) runs the team's stack method unchanged.

Files: `core.py` (method, no microscope), `solver.py` (acquisition on the session). Offline check on the recorded
stacks: `research/s2_bottom_up/offline.py`.
