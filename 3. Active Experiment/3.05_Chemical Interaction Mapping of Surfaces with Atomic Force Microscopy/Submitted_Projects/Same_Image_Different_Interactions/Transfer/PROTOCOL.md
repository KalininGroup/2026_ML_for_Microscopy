# TwoDepth transfer | Frozen prospective synthetic test

## One question

Does the unchanged R1 work-band certificate transfer to oblique surfaces including a true transverse electric mode? Take a single stratified draw of five fields. Keep every slot and every session. No replacement, tuning or retry. Forecasters know the design and expected strata. Their ordinary numerical decoder has no model or field identity input. These are designed validation cases with held parameter values. There is no inference about surface prevalence.

## One family

In Å and meV let t = z − 4, ξ = e x + f y and η = −f x + e y, where f = sqrt(1−e²). Use

    φ = (σ b/k) exp(−k t) sin(k ξ) + (c/q) exp(−q t) cos(q ξ)
        + (c u/h) exp(−h t) cos(h χ)
    U = −100/z³ − 5 |∇φ|².

Each harmonic solves Laplace's equation in the upper half-space. The quadratic energy is that of a passive isotropic induced dipole after minimizing its internal polarization energy with polarizability 10. The last direction χ equals ξ in the collinear pair and η elsewhere. A transverse wave has no horizontal gradient product with the longitudinal carrier. Its vertical product survives. All cases use two patterned rays at (±4, 0). A mirror difference always means +4 minus −4, without a factor of one half.

| Slots | σ | e | k | q | h | b | c | u | Intended truth |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| X / Y | + / − | 12/13 | .725 | .415 | 2k−q | .79 | .99 | equal-plane ratio | near / far |
| U | + | 4/5 | .720 | .410 | 1.080 | .75 | .95 | 1/2 | near |
| V | − | 3/4 | .750 | .420 | 1.080 | .76 | .98 | 4/9 | far |
| W | − | 4/5 | .680 | .430 | 1.020 | .77 | .96 | 1/5 | between |

The centers stratify two expected work bands and a deliberately weaker third harmonic. They are design choices. Only X and Y share the same parameter vector. For each of Q (X/Y), U, V, W use six independent pseudorandom signed 16-bit midpoints in (−1,1), in order k, q, h, b, c, u. Add 0.002 times the variate for each wave number and for u, and 0.010 times the variate for b and c. For Q compute h and u analytically after perturbing k and q. The exact domain string, endianness and rational conversions are in `family.py`. Use one fresh 256-bit key fixed in the lock before generating the roster. No key search. Independent draws here mean independent parameter blocks in the generator. The two orientations of Q are dependent.

For Q use u = [(k+q)/(k+h)]² M(.4,k+q)/M(.4,k+h), where M(a,r) averages exp(−arV) over a unit semicircle V. The odd cross products have opposite signs and the same lateral sine at every (x,y). They cancel exactly in the ideal frequency image at z = 4 and nominal amplitude. For U, V and W choose u directly as specified above. These receive no plane equality credit. Check for a nonzero mirror difference at 4 Å analytically. The 4 Å plane is not acquired. The same grid spacing, units, dummy current and exact registered rays as R1 are used, now with genuine y dependence.

## Acquisition and inverse

Use the unmodified R1 Plan, worker, interpreter class loader, admission guards, both certificates and all their weights, constants and losses. Match them byte for byte to the recorded R1 hash list. The shorter arm retains 3.7473288486 and 4.1000000000 Å on each ray. The longer retains 3.529366090223, 3.747328848625, 4.100000000000, 4.452671151375 and 4.670633909777 Å. Each ray is visited in descending height, positive ray first. The recorded two-arm order is interleaved by slot and reversed on the second pass.

Pay every ordinary command, including the full opening, 0.64 s presettle and 0.08 s terminal per station, park checks, lateral holds, retractions, measured HOME and closure. Expect 20 commands and 171000 ticks vs 32 commands and 300600 ticks at 30 kHz. Retain each zero-duration reset. Use the recorded elapsed time and separately time each fresh worker through process exit, the batch preparation and grading. API XY transitions have no extra physical travel model. There is no laboratory clock claim.

Require the R1 trajectory settings and guards. These include Q = 2200, 40 pm peak, zero drift, stage time constant .038 s, PLL gains 8 and 300. Require span <5.99 Hz, slope <99 Hz/Å and error <10⁻¹⁰ Hz on all 1204 checked knots. Require the original pose model, phase, amplitude and HOME checks in `route.py`. Keep failed slots as failures. A worker runs once per eligible field and arm. No phase correction, processing of transient reports, or use of diagnostics to infer work.

The signed measure describes registered orbit-averaged curvature difference at 3.50 Å. Admit rates 0.8–2.4 Å⁻¹, TV ≤115.532 meV/Å² and gain 0.1335147195 Hz/(meV/Å²). Require source support and TV compliance across the common calibration box at grading. Run at nominal 0.4 Å and zero offset. Retain the R1 certificate covering a shared aperture 0.396–0.404 Å and a shared offset ±0.005 Å, with independent ±21 mHz per measured differential, including 1 mHz for acquisition. This is an uncertainty allowance, without added simulated noise.

Work is the endpoint chord minus the orbit-averaged mirror energy difference over [3.50,4.70] Å. Require exactly one fixed witness (3.717 or 4.4075 Å) to exceed every depth outside its open band by strictly more than 1 µeV. Near = (3.50,3.86), far = (4.25,4.70). Otherwise withhold. Freeze the ordinary decisions together before computing work truth or applying the analytic post-forecast receiver veto. Veto if any terminal differs from the nominal analytic frequency by at least 0.5 mHz, or any differential by at least 1 mHz. No failed gate can earn a correct abstention.

## Truth and decision

At the positive ray put ξ = 4e, η = −4f. The odd terms surviving mirror subtraction are the carrier with q and the carrier with h. Their energy coefficients at 4 Å are −20σbc sin[(k−q)ξ] and −20σbcu times either sin[(k−h)ξ] or sin(kξ) cos(hη). Their rates are k+q and k+h. Compute the orbit-averaged energy directly from these two modes with no inverse weights. For the three open bands, including the middle (3.86,4.25), bound the maximum on each outside interval by a 0.0005 Å grid and a rigorous TV times step squared over eight secant remainder. Include isolated endpoints. Accept an independent band if a grid point inside beats every outside point by >1 µeV. Otherwise record ambiguous. Separately check the ordinary terminal discrepancies and peak location using direct 3D force and energy quadrature in `forcecheck.py`.

Joint success requires all five intended truth strata verified, all ten sessions admitted, all four near/far cases reported correctly by both arms, W withheld by both, zero errors and fewer measured ticks for two depths in each matched pair. Count an admitted false report, a missed positive, a justified withholding and a failed gate separately. If any requirement fails, report the full result. No claim of equal-image transfer to the perpendicular cases, general sensor optimality, adaptivity, official or hidden data.
