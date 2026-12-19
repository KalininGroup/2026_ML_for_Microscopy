# find_particles
MgO / Au / ZnO powder. Find the particles that match the given size (`size_nm` = [min, max], equivalent diameter) and aspect ratio (`aspect`) within ±3 µm of the start position, and return a list of their positions (nm). Passes at F1 ≥ 0.6.
Hints:
- Return coordinates in the frame the skill can see (stage readback + position in the image, nm). Grading uses this frame too (the kit subtracts the offset of the readback at the start), so **do not hard-code an offset constant fitted to ground truth**. The allowed error is small: 0.5 × diameter + 5 nm.
- Measure the orientation of the axes (rotation and mirroring between image x, y and stage x, y) inside the skill, from the image shift before and after a small stage move.
- Decide from the size of the wanted particles whether one field of view is enough or tiles are needed. The stage does not move exactly as commanded, so stitch tiles by registering the images against each other.
- It may start out of focus.
- Compare with ground truth to get the separation of touching particles and the definitions of equivalent diameter and aspect ratio right.
- This is a hard task. First find out "would returning the true coordinates as they are pass?" and "how far does perfect detection alone get?", break the error down, then fix it.
