# tem_autofocus
Magnification 200,000x, holey carbon film with Au particles. The objective lens starts 0.5-3 µm out of focus. Bring the true defocus below 50 nm.
Hints:
- The focus readback (`optics.focusing.tem.defocus`) is 0 at the start. As on a real instrument, that 0 says nothing about where true focus is. Use it only for relative changes.
- The example (searching for minimum contrast with 27 images) succeeds but is slow. The task is to take fewer images.
- The shift between two images taken with the beam tilted by ± is proportional to defocus × the difference in tilt angle. Built by hand with manual beam tilt, this gives the defocus, sign included, from few images. Spherical aberration and astigmatism matter near focus.
- Thon rings, or a combination with minimum contrast, can also be used.
- It must also work when the field of view is only a hole, or when there are few particles.
