# Video narration (English)

**Slide 1.** Team Tilcayos, Challenge 2.4: the Titan column, level one. A Titan TEM column hides the true position, field width and strength of four projection lenses and two image deflectors: eighteen numbers. We may only move one element at a time and photograph a 463 nanometre grating.

**Slide 2.** From each image we extract five physical observables: the beam centre, the magnification from the grating period, the radius of the illuminated disc, and the grating rotation. We use the organisers' design of 37 settings, only 37 of 3000 acquisitions. Its Fisher information says all eighteen parameters are identifiable in principle.

**Slide 3.** The method is a physics model, not a black box. We calibrate the bias of our own image analysis on simulated images, fit the public column model, run four fits that differ only in blind choices, and take the median. Then we shrink it towards the design, because the model fit overshoots. The hidden truth is never used.

**Slide 4.** Our key finding: the data contain the answer. The hidden truth has a lower cost than our estimate, but along the path between them the cost rises fifty-four times, and eighty-two percent of that comes from a single image: projector two at 1.1, where the grating period is under three pixels. Deleting it loses projector two; keeping it creates the ridge.

**Slide 5.** Results, with the same frozen protocol on three practice seeds. Seed three scores 0.578 with the official scorer, against 0.414 for the design. But on seeds 777 and 5 we stay below the design. The mean, 0.46 against 0.43, is not significant, and we say so. Without shrinkage the method would be worse than doing nothing.

**Slide 6.** Our identifiability map: the lenses are well determined, but deflector position and gain only coarsely, because a deflector shifts the beam by gain times lever arm. Every rule had to pass a multi-seed test. Next, lens excitation ladders and deflector steps with the specimen out would break these degeneracies. Code, tests and provenance are open on GitHub.
