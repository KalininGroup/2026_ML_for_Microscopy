# Additional out-of-family validation

Claude independently proposed four extra transfer tests before the first full midpoint sweep finished. Keep the settings in MIDPOINTS.md except for the following (theta, eps, w0/w1).

- (1.03, 7, 0.8)
- (1.07, 5, 0.8)
- (1.09, 8, 0.8)
- (1.05, 6, 0.85)

Use for the mismatch study as an external set. Report every run, including failed points, separately. In the first three cases interpolate only theta against the corresponding endpoints. In the last, interpolate in theta and tunnelling ratio using the four corners. Do not select points after seeing agreement. Never adjust sealed predictions. Start with the novel coupling to put multiple axes at risk early.
