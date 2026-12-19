# Phase A — STEM measurements

The pixel scale comes from the C–C peak, set to 1.42 Å. That peak sits at 9.04 px, so one pixel is 0.1571 Å and the field is 8.04 nm across. The notebook's 16 nm field of view is not the ruler.

The sheet does not move as one rigid shift. On a 4×4 grid the frame-to-frame shift has a median size of 0.45 Å, and the row component already scatters by 0.22 Å from tile to tile. After that local shift, 50% of atoms have a partner within 2.2 px in the next frame (worst frame 25%). The other half are misses or atoms at a hole. Long tracks across all 50 frames are not available, and the silicon cut below does not pretend they are.

Detected atoms fall from 2042 to 1363. Raw Si labels run from 14 to 29 per frame. Only about 4 of those labels in a given frame still have a Si label within 0.35 Å on the next frame, 202 confirmations in all.

Across frames, the center of the repeated Si–C distances is 1.603 ± 0.010 Å, 1.129 ± 0.007 times the C–C bond. That uncertainty is how little the center moves from frame to frame, not the scatter of the bonds. The histogram of the individual bonds peaks at 1.600 Å and is 0.25 Å wide.

Neighbors are counted inside 1.82 Å, the gap between the first and second C–C shells. Threefold means three carbons and no gap wider than 150°. Edge means fewer carbons than that: a hole edge, or a neighbor the cutoff dropped. 68 threefold observations at 1.540 ± 0.013 Å (1.084 times C–C); 114 edge observations at 1.627 ± 0.014 Å (1.145 times C–C). Not used as a length: fourfold (2), other (2).

The C–C histogram is 0.089 Å wide. Inverting it at 300 K, as if that width were thermal, gives 3.25 eV/Å². Phonon and elastic measurements put the C–C stretch at 25–45 eV/Å², a factor of 8–14 stiffer. That stiffness would vibrate by 0.024–0.032 Å, and a 33.5 s frame averages those vibrations away. Atoms that do match the next frame still scatter by 0.126 Å on a bond after the local shift is removed. That number is an upper bound on localization error, because some of the tile's shift is still left in it, and it is already larger than the histogram width. The width is accounted for without any thermal motion. The peak position is what the movie measures.

Phase B uses PBE, spin-polarized, with no dispersion. A PBE-D3 rerun is reserved for the buckling height of threefold Si.
