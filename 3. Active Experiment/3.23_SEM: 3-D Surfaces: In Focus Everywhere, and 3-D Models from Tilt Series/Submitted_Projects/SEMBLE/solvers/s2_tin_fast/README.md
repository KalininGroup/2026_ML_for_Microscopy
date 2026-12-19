# s2_tin_fast

Tin balls (S2-a, S2-b), fast: Petar's ball model (substrate from focus, balls as spheres from the aBSD sum) on frames
recorded at the fastest scan rate, plus one survey frame at a lower magnification in which the balls cut by the
border of the task field are whole. Classical image processing, no learning, SmartSEM calls only.

Steps: an InLens scout on small frames finds the substrate focus; S2-b sets the stigmators from 5 images (Petar);
S2-a takes one survey frame at 1/2.5 of the magnification, where the balls cut by the task border are whole
(sub-pixel contour, arcs split at the corners where balls touch, least-squares circles, radius offset calibrated on
balls whole in both frames); the four aBSD segments and an InLens stack at the fastest scan (S2-b: scan rate 2);
Petar's ball model (reconstruction/s2_ball); more task frames only where the surface is beyond the stack's reach.

Practice seeds on the SEM twin (score at the time the solver returns, as the organisers count it): S2-a seeds 1, 2,
3, 4: 0.68, 0.71, 0.52, 0.60 (height RMS 35 to 78 nm, 26 to 41 s). S2-b seeds 1, 4: 0.68, 0.52. The old S2 tin
solvers scored about 0.40 to 0.57 (S2-a) and 0.45 to 0.60 (S2-b). Not yet checked on the validation seeds.
