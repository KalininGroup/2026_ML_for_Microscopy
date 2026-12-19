## Facts measured by people (with their own probes on the twin)

These were given to the factory, not learned by it. Check them with an experiment if your results disagree.

- Tilting by ±t shifts the image by 2 · error · sin(t) (measured slope 0.0358/µm at ±1°, theory 0.0349).
- The stage tilts 2-15 % short at random. Turn each raw shift into a height estimate with the READ-BACK angles
  (shift / (sin a+ - sin a-)) and judge repeats on those estimates, not on raw shifts (a raw 30 nm limit called
  good data junk, and the skill then moved Z wrongly).
- Never project a measured vector on its own direction (that is always positive). Calibrate a signed response
  k = (h(Z+dz) - h(Z)) / dz at each magnification used; error = dot(h, k) / dot(k, k); |k| near 1 for height
  estimates (outside 0.7-1.4 means junk).
- The jury's bench does not reset Z, so start errors can reach about ±90 µm (seen -71..+70 µm and +52 / -54 µm). A
  skill that met junk data and ASSUMED a positive error moved Z the wrong way (-54 -> -109 µm).
