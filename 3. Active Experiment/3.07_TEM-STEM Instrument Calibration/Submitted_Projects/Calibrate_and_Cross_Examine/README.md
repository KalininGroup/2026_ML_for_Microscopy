<img src="docs/logo.svg" width="72" alt="Twin Referee logo: a lens focusing an electron beam that is drawn as a tick">

# Calibrate, then cross-examine

**Reading a microscope from half a megabyte of images, and saying honestly what those images cannot tell.**

Entry for challenge 3.7, TEM/STEM Instrument Calibration, at the Machine Learning for Microscopy Hackathon 3 (December 2026). It is a
companion to our 3.9 entry, [Twin Referee](https://github.com/tammy357/microscopy-challenge-3.9), which audited the physics of the same
digital twin, and it uses what that audit found.

**Our answer for track A is [`mystery-A.profile.json`](mystery-A.profile.json).** For track B on real data, what a profile can hold
is in [`trackb-graphene.profile.json`](trackb-graphene.profile.json), and what it cannot is in the issue drafts.

**A calibration certificate:** [`docs/calibration-certificate.md`](docs/calibration-certificate.md) states every value with its
expanded uncertainty, its uncertainty budget, what it is traceable to, the results before and after our adjustment, and the known
biases on a real instrument, in the form ISO/IEC 17025 asks of a calibration certificate (it is not an accredited calibration). The
submitted profile also carries TEM-view's own calibration records, with their uncertainties, so TEM-view marks those values as
measured from data.

Built with Claude (Anthropic), which wrote the code and ran the fits, and Valency MCP Bond, which this repository's own code calls to
check the literature that track B leans on ([`calib37/sources.py`](calib37/sources.py)).

**See it in your browser:** the [calibration tab of the Referee Court](https://tammy357.github.io/microscopy-challenge-3.9/court/#calib),
a static page from our 3.9 entry, shows the answer with its uncertainties, lets you walk along the curve the data cannot see, and plots
the cache trap, all from the recorded results here. Its ask box puts a question in plain words, such as "why can't Cc and dE be
recovered?", to Claude, which answers from those recorded results and cites them; the page's own code then checks every number in the
answer against the entry it cites. Or run everything in Colab:
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tammy357/microscopy-challenge-3.7/blob/main/notebooks/calibrate_mystery_A.ipynb)

## In short

- We fit every acquisition of the mystery instrument by simulation, one pixel at a time. TEM-view renders the same acquisition with
  trial values, and we minimise the Poisson deviance between the data and the simulation. At our answer, what is left over in all three
  acquisitions looks like pure counting noise.
- Two of the eleven scored parameters cannot be recovered by anyone: TEM-view uses Cc and dE only through their combined focal spread.
  We predicted this from the twin's source code and wrote it down before fitting, then proved it: two profiles with the same focal
  spread give bit-identical images. We report the focal spread, and submit the Cc and dE that maximise the expected score.
- Our own synthetic test caught **a trap in the twin**: TEM-view caches its atomic potentials with the pixel size rounded, so in one
  session the same settings can give a different image depending on what was simulated before. With a fresh twin for every
  magnification, the focal series pins magCal to 4 parts per million, and on six synthetic instruments with known answers, scored by
  the organisers' own `score_profile.py`, the nine identifiable parameters score a mean of 98.2 with uncertainties that match the
  actual errors.
- Track B on real data: the organisers' own HAADF video of Si-doped graphene, with graphene's 1.42 Å bonds as the ruler. It shows
  that the frames cover 8.1 nm, not the 16 nm they are labelled with, that the real scan distortion changes from frame to frame by more
  than the challenge's tolerance, and that TEM-view cannot match this microscope's sharpness or its Si/C contrast at any setting. What
  a profile can hold is in [`trackb-graphene.profile.json`](trackb-graphene.profile.json). Our code checks the literature behind it
  through Valency MCP Bond, and that check caught a citation we had copied from the challenge materials with the wrong authors.
- Every value comes with an expanded uncertainty, an uncertainty budget and a traceability statement in a
  [calibration certificate](docs/calibration-certificate.md), and the submitted profile carries TEM-view's own calibration records.
- Then the cross-examination. We recorded the same acquisitions on our repaired twin from the 3.9 audit, which puts back six pieces of
  physics TEM-view leaves out, and calibrated that data with TEM-view as shipped. The geometry comes back right, but the focal spread
  comes back 2.4 times too large, the illumination angle collapses to its lower limit, and the STEM source size is 0.22 Å too large.
  Applying the fixes one at a time pins each error on a single finding of the audit, and the misfit itself gives the errors away.

## Track A: the mystery instrument

| Parameter | Our value | Statistical uncertainty (1σ) | Read from |
| --- | --- | --- | --- |
| CsUnc | 2.32671 mm | 0.00009 mm | TEM focal series |
| focal spread D | 38.83 Å | 0.18 Å | TEM focal series |
| Cc | 1.894 mm | not identifiable, see below | the point on the curve of constant D with the best expected score |
| dE | 0.495 eV | not identifiable, see below | as for Cc |
| convTEM | 0.1053 mrad | 0.0007 mrad | TEM focal series |
| magCal | 0.968706 | 0.000004 | TEM focal series and HAADF-STEM together |
| camLCal | 1.04704 | 0.00002 | gold diffraction |
| ellip | 0.03391 | 0.00004 | gold diffraction |
| ellipAng | 24.07° | 0.04° | gold diffraction |
| sourceSize | 0.8623 Å | 0.0005 Å | HAADF-STEM |
| scanAspect | 1.03959 | 0.00002 | HAADF-STEM |
| scanShear | −0.686° | 0.001° | HAADF-STEM |

The uncertainties come from the curvature of the deviance at the answer, which is what the counting noise alone allows. They are tiny
because the model is exact here: the data were made by the same twin. On synthetic instruments with known answers the errors are of
the size these uncertainties say (below), so we trust them.

![Data, fitted twin and residuals for the three acquisitions](docs/fit.png)

*Top: the mystery data. Middle: TEM-view with our profile. Bottom: the residual in units of the Poisson noise. The deviance per pixel
is 1.001 for the focal series and 0.997 for the STEM image, what pure noise gives. For the diffraction pattern it is 0.90; many of its
pixels hold only a few counts, and pure noise then gives less than 1 (0.92 on synthetic data with a known answer).*

### How

- **Same specimen, so compare pixels.** The diffraction speckle and the STEM lattice of the data line up with the twin's own specimen,
  so at the right profile the simulation and the data differ only by counting noise. Every fit minimises the Poisson deviance between
  the data (about 200 counts per pixel) and the simulation scaled to the same mean.
- **Diffraction** (camLCal, ellip, ellipAng): a grid in camera length, then in ellipticity and axis, then a joint refinement.
- **HAADF-STEM** (magCal, scanAspect, scanShear, sourceSize): the field holds two lattice orientations, which confuses a first guess
  from Fourier peaks, so each parameter is first scanned on a coarse grid against the image itself, then all four are refined
  together. camLCal from the diffraction fit is used here, because the dark-field collection angles depend on it.
- **TEM focal series** (CsUnc, D, convTEM): a grid over the allowed ranges, then Nelder-Mead on the sum of the five deviances, at the
  STEM magnification, because the field of view of every image mode is `fov × magCal` in TEM-view.
- **The magnification from both, with a fresh twin.** The focal series turns out to pin the magnification far more tightly than the
  STEM image does, but only if every change of magnification gets a fresh TEM-view process (the trap below). So magCal is then set
  by a line search on the summed TEM and STEM deviances, the STEM aspect, shear and source size and the TEM Cs, D and convergence
  are refitted at it, and the two steps are repeated once.
- **Uncertainties** come from the curvature of the summed deviances, jointly for the seven parameters that share the magnification,
  and from the diffraction deviance for its three. The synthetic tests below check them against known answers.

## What the data cannot tell, said before fitting

[`PREREGISTRATION.md`](PREREGISTRATION.md) was committed (`59763d2`) before any parameter was fitted. It made four predictions from
TEM-view's source and our 3.9 audit. All four held ([`results/checks.json`](results/checks.json)):

1. **Cc and dE cannot be told apart.** TEM-view uses them only through the focal spread
   `D = Cc · rel · sqrt((dE / 2.355 / E)² + dVV² + 4·dII²)`. Its STEM probe ignores chromatic blur altogether (finding 4 of our audit),
   and diffraction never uses them. Two profiles with the same D but Cc 2.15 mm, dE 0.3 eV and Cc 1.15 mm, dE 1.2 eV give images that
   differ by exactly zero. On mystery-A the deviance is identical to 17 significant figures at five points along the curve, while
   moving Cc by 5 % across it costs about 450. A change in Cc and a change in dE move the TEM images in the same direction (cosine
   0.999995).
2. **The other nine are identifiable,** each from one acquisition, as the figure below shows.
3. **The magnification reaches the TEM images,** more strongly than we expected. From the focal series alone, with a fresh twin for
   every value, magCal is 0.968705 ± 0.000004, the same as our final answer from both image types (0.968706). Our first estimate from
   STEM alone, 0.968800, was off by one cache tread (the trap below).
4. **Thickness does not confound the source size in this twin:** the HAADF image changes by one part in ten million between 5 and
   40 nm (finding 5 of our audit). On a real microscope it would.

![Cc and dE along the curve of constant focal spread, and which acquisition sees which parameter](docs/identifiability.png)

**What we submit for Cc and dE.** Only D is known, so the honest answer is a curve, not a point. The scorer still needs one value of
each, so we take the point on the curve that maximises the expected score, with Cc and dE uniform over the allowed ranges: Cc 1.894
mm, dE 0.495 eV. On the curve, 68 % of the probability lies between Cc 1.29 and 2.01 mm and between dE 0.41 and 1.02 eV. Staying on
the curve means the submitted profile still makes the same images as the data, so it remains a working twin of this instrument. If the
organisers drew Cc and dE some other way, the expected score changes, and no method can do better without more data.

## A trap in the twin, found by our own synthetic test

Our first answer (commit `d92f655`) fitted the four STEM parameters with one simplex, in one long-lived TEM-view process. On synthetic
instruments it recovered magCal and scanAspect with errors of up to 4e-4, much worse than the counting noise allows, and on one of
them the misfit at the true answer was lower than at ours: the optimiser had stopped early. The cause was in TEM-view, not in the data.
TEM-view caches each projected potential under a key that rounds the pixel size to 1e-4 Å (`maps()` in `js/sim.js`). In one session,
an image at a new magnification reuses the potential built for an earlier one within about 1.1e-4 in magCal (4.5e-4 for the 5 nm STEM
field), so **the same settings give a different image depending on what was simulated before.**

![The TEM misfit against magnification, in one TEM-view process and with a fresh one for every value](docs/cache.png)

*The same five TEM images of a synthetic instrument with a known answer (seed 11), compared with its noisy data across magnification.
In one long-lived process, sweeping upwards, the misfit jumps and then freezes, with a floor about 1e-4 wide that contains the true value; at the
same settings it differs from a fresh process's by up to 3000. With a fresh process for every value it is a smooth parabola with its
minimum at the true value, rising by 28 for a change of 2e-5. [`scripts/cache_demo.py`](scripts/cache_demo.py) reproduces it in two
minutes.*

Ordinary use never meets this, because TEM-view's field-of-view control moves in large steps. Calibration does: it moves the
magnification by exactly such tiny amounts, a local optimiser stops on whichever step edge it meets, and other parameters (the
illumination angle above all) bend to fit the wrong field. Our pipeline now starts a fresh TEM-view process whenever the magnification
changes ([`calib37/twin.py`](calib37/twin.py)). For TEM-view itself the fix is one line, keying the cache with the full-precision pixel
size; it is issue 4 in [`docs/issue-draft.md`](docs/issue-draft.md), and our 3.9 audit reports it as
[finding 7](https://github.com/tammy357/microscopy-challenge-3.9/blob/main/findings/07-cache-history.md), with a short reproduction:
in one session, a TEM image asked for at magCal 0.96885 right after 0.96876 is the 0.96876 image, bit for bit.

## How well does it work? Synthetic mystery instruments

We drew six synthetic mystery instruments at random from the allowed ranges (seeds 11 and 23), recorded the same three acquisitions
on TEM-view with Poisson noise at 200 counts per pixel, fitted them blind with the same code and scored them with the organisers'
`score_profile.py`. Each was fitted twice, by our first version and by the final one with a fresh twin for every magnification
([`results/synthetic_v1_c.json`](results/synthetic_v1_c.json) and `_v1_d`, [`results/synthetic_c2.json`](results/synthetic_c2.json)
and `_d2`).

![The same six synthetic instruments fitted by the first and the final version, scored by the organisers' scorer](docs/synthetic.png)

- **The nine identifiable parameters** now score a mean of 98.2 (97.1 before the fix) and a median of 99.7. The magnification comes
  back within 1e-6 to 5e-6 of the truth (5e-5 to 3.6e-4 before), the scan aspect within 6e-5 (4e-4 before).
- **convTEM is the weakest of them** (median 91, lowest 71). It reaches the TEM images only through the spatial-coherence envelope,
  which is weak at these defoci, so it is poorly determined when the convergence is small. Our uncertainty says so: 0.001 to 0.008 mrad
  across the six instruments.
- **The uncertainties are honest.** Over the 54 identifiable values, the error divided by our reported 1σ has a root-mean-square of
  0.96; 36 of the 54 lie within 1σ and all 54 within 2σ, as a normal distribution would give.
- **Cc and dE are a lottery** (median scores 22 and 13), as the identifiability analysis says they must be: only their focal spread is
  in the data, and it comes back within 1σ every time. Their score depends on where the hidden pair happens to sit on the curve.
- **Totals** run from 81.1 to 93.8; nearly all of the spread is Cc and dE. For mystery-A we therefore expect about 85: about 98 on the
  nine identifiable parameters and an expected 24 on the pair.

## Track B on real data: the organisers' own graphene video

The cross-examination further down uses a stand-in for reality. For real data we used the HAADF-STEM video of Si-doped graphene
that this hackathon already ships for challenge 2.2: 50 frames from a Nion UltraSTEM 200 at 100 kV, 30 mrad convergence, HAADF from
80 mrad, 33.5 s per frame, with the authors' atom positions and C/Si labels (Kalinin, Dyck, Jesse and Ziatdinov, *Science Advances* 7,
eabd5084, 2021; settings from the paper's methods). We chose it because its settings are published, it comes with labels, and
graphene is a near-perfect internal standard: every C–C bond is 1.42 Å. It has limits, and we kept to them. There is no focal series,
so it says nothing about Cs, Cc or the focal spread, and nobody knows its true source size, so we report what TEM-view would need to
match it rather than a "true" value. Code: [`calib37/trackb.py`](calib37/trackb.py) for the real frames and
[`calib37/trackb_twin.py`](calib37/trackb_twin.py) for the same measurements on TEM-view; results in
[`results/trackb.json`](results/trackb.json) and [`results/trackb_twin.json`](results/trackb_twin.json).

![Track B: real graphene against TEM-view](docs/trackb.png)

**What the real microscope did**, measured frame by frame, so that the spread between frames is the uncertainty:

- **Scale.** The bonds put the pixel at 0.1582 Å, so the 512-pixel frames cover 8.1 nm, not the 16 nm the challenge
  notebook gives. (The paper's figure captions give an image size of 16 nm and no pixel count. If its frames were 1024 pixels wide,
  a 512-pixel crop would have 0.156 Å pixels, close to what we measure, but we cannot confirm that from the paper.) Taken at its
  label, every distance in these frames would come out twice too large. This is what an internal standard is for.
- **Scan distortion.** Aspect 0.9625 ± 0.0068 and shear -0.77 ± 0.44°, over
  the 32 frames whose bonds fit within 0.2 Å (the later frames are too disordered by the beam). The scatter between frames is
  larger than the challenge's own tolerances (0.005 and 0.3°): the specimen drifts during each 33.5 s frame, so a real "scan"
  distortion is partly drift and changes from frame to frame.
- **Sharpness.** The mean carbon column is 0.807 ± 0.019 Å wide (FWHM of a Gaussian fitted to the mean column).
- **Z-contrast.** A Si atom is 3.2 times as bright as a C atom, a Z exponent of 1.38 ± 0.04 from integrated intensities
  (1.37 ± 0.05 from peak heights), over 842 Si atoms in 50 frames. The Si peaks are not clipped: their median is half of each
  frame's range.

**What TEM-view does with the same specimen.** TEM-view has its own Si-doped graphene, and we measured it with the same code at the
real pixel size. It cannot run at 100 kV (it offers 80, 200 and 300 kV), and it always sets the HAADF inner angle to three times the
convergence angle, so we used two 80 kV stand-ins scaled by the ratio of the wavelengths (1.128): one with the probe matched
(33.8 mrad, so the detector starts at 101 mrad) and one with the detector matched (90 mrad, so a 30.1 mrad probe). Both give the same
answers:

- **It cannot be as sharp as the real microscope.** Even with a source size of 0.05 Å its carbon columns are 0.86 to
  0.88 Å wide, against 0.81 Å in reality. No source size closes the gap, and drift during the real frames
  can only widen the real columns, so the gap is if anything understated. We have not traced its cause in TEM-view's code.
- **Its silicon is too bright.** TEM-view's Si is 4.4 to 4.5 times as bright as C (exponent 1.71 to 1.74),
  against 3.2 (1.38) in reality, and the gap grows with the source size. Our 3.9 audit found TEM-view's
  Z-exponent of 1.61 within its pre-registered range for heavier atoms compared with each other; this real pair, a single Si
  against carbon at an 80 mrad inner angle, sits just below that range's lower limit of 1.4. The law was never meant for this pair, but
  it is a reminder that a real exponent depends on the detector and the atoms compared. The literature offers a reason the real
  exponent is low: Treacy (*Microscopy and Microanalysis*, 2011) found that measured dark-field exponents of light atoms, including
  the atom-by-atom measurements of Krivanek and colleagues (*Nature* 464, 571, 2010), fall systematically below the prediction for
  elastic scattering, and proposed that inelastic scattering into the detector is the cause. TEM-view's steeper light-atom contrast
  fits that picture; we have not checked in its code which kinds of scattering it counts.

So for this real instrument TEM-view cannot reproduce the voltage, the detector geometry, the sharpness, the Si/C contrast or the
frame-to-frame scan distortion, whatever its profile says. Each is a number with the code that measures it, and each is in the issue
drafts. The values a profile can hold, with their uncertainties, are in the annex of the calibration certificate.

**The literature, checked by code.** Every source track B leans on (the dataset's paper, graphene's bond length, and the two papers on
light-atom contrast) is checked by [`calib37/sources.py`](calib37/sources.py) through Valency MCP Bond: does it resolve, to the DOI we
cite, with the authors we name, and does the search stored beside it still find it? The attribution check caught a mistake we had
copied: the challenge 2.2 README credits the dataset's paper to Valleti, Ziatdinov and Kalinin, but its arXiv and PubMed records list
Kalinin, Dyck, Jesse and Ziatdinov, and we now cite them. Reading the paper itself (arXiv:2006.10267) confirmed the settings above,
and its figure captions give the 16 nm image size behind the label. The lookups we made while writing are in
[`results/sources_lookup.json`](results/sources_lookup.json) with Valency's request ids. Run live from this code on
2026-12-17 (8 calls through Valency MCP Bond, [`results/sources_check.json`](results/sources_check.json)): all 4 of 4
sources resolve to the DOI we cite, with every author we name on the record; each is found first by the search stored beside it; the
challenge 2.2 attribution fails on Valleti; and the hash-chained log is intact.

## Cross-examination: what a calibration with this twin gets wrong (track B, by simulation)

Track B asks for real data, and we have no microscope. What we do have is the 3.9 audit, which found six places where TEM-view leaves out
physics, and a repaired twin with all six fixed. So we used the repaired twin as a stand-in for a microscope that obeys that physics:
it recorded the same three acquisitions with our mystery-A profile, Poisson noise was added exactly as in the challenge data, and the
same pipeline calibrated it with TEM-view as shipped ([`calib37/crossexam.py`](calib37/crossexam.py),
[`results/crossexam.json`](results/crossexam.json)).

![Shift of each calibrated value, in units of the challenge tolerance](docs/crossexam.png)

| What | True | Calibrated with TEM-view as shipped |
| --- | --- | --- |
| focal spread | 38.8 Å | 93.5 Å, 2.4 times too large |
| convTEM | 0.105 mrad | 0.005 mrad, the lowest value TEM-view allows |
| sourceSize | 0.862 Å | 1.087 Å, +0.22 Å |
| CsUnc | 2.327 mm | 2.333 mm, an eighth of the tolerance |
| camera length, ellipticity, scan geometry, magnification | | all within 2 % of the tolerance |
| deviance per pixel, TEM / STEM / diffraction | about 1 / 1 / 0.9 | 2.35 / 1.23 / 0.91 |

One fix at a time separates the causes ([`results/crossexam_fix01.json`](results/crossexam_fix01.json), `_fix04`, `_fix05`):

| Reality | Focal spread | convTEM | Source size | Deviance per pixel, TEM / STEM |
| --- | --- | --- | --- | --- |
| truth | 38.8 Å | 0.105 mrad | 0.862 Å | about 1 / 1 |
| fix 01 only: atoms keep their weight (finding 1) | 93.7 Å | 0.005 mrad | 0.863 Å | 2.34 / 1.00 |
| fix 04 only: energy spread blurs the probe (finding 4) | 38.6 Å | 0.107 mrad | 1.093 Å | 0.99 / 1.32 |
| fix 05 only: dark field on one scale (finding 5) | 38.6 Å | 0.107 mrad | 0.860 Å | 0.99 / 1.02 |

So the whole TEM error comes from finding 1: at this pixel size the shipped twin gives atoms extra scattering weight, and a
calibration explains real contrast with the wrong coherence knobs. The whole source-size error comes from finding 4: the shipped
twin's probe ignores chromatic blur, so the calibration pours it into the source size. Fix 05 does not matter here. (With the
first version of the pipeline, fix 05 seemed to leave a misfit in the focal series, 1.05 per pixel; that was the cache trap, and it went
away with a fresh twin for every magnification. All cross-examination numbers here come from the final version.)

What this means for anyone calibrating a real instrument with TEM-view as shipped:

- **The geometry is safe.** Camera length, projector ellipticity, magnification and scan distortions do not depend on the physics the
  twin gets wrong; they come back within 2 % of the tolerance.
- **The coherence parameters are not.** The focal spread, and with it the information limit and Cc·dE, would come out far too large,
  and the illumination angle far too small. The twin explains real high-frequency contrast with the wrong knobs.
- **The STEM source size absorbs chromatic blur** the twin's probe leaves out, so it comes out too large.
- **The misfit is the warning.** A deviance per pixel well above 1 on data of known noise says the twin cannot reproduce the data at
  any setting of its knobs. We suggest checking it before trusting any calibrated value.

These are written up in the format of TEM-view's "Twin vs. reality discrepancy" issue template in
[`docs/issue-draft.md`](docs/issue-draft.md), ready for its author.

## Run it

You need Node.js 20 or later, Python 3.10 or later and git.

```bash
pip install -r requirements.txt
sh scripts/get_twin.sh                       # TEM-view at the organisers' pinned version, and their kit with the mystery-A data
python -m calib37.run mystery                # about 10 minutes: results/mystery-A.profile.json and mystery-A.fit.json
python -m calib37.checks                     # the four pre-registered predictions
python scripts/cache_demo.py                 # the cache trap, in two minutes
python -m calib37.run synthetic --n 3 --seed 11 --tag c2     # synthetic instruments, fitted blind and scored by the organisers' scorer
sh scripts/get_graphene.sh                   # the real graphene video of challenge 2.2, for track B
python -m calib37.trackb                     # the real frames: scale, scan geometry, sharpness, Si/C contrast
python -m calib37.trackb_twin                # the same measurements on TEM-view's own graphene
python scripts/trackb_profile.py             # trackb-graphene.profile.json
python scripts/figures.py
python scripts/claims.py                     # recomputes every number the README and summary quote, and checks the text
python scripts/certificate.py                # docs/calibration-certificate.md and the calibration records in the profile
VALENCY_TOKEN=... python -m calib37.sources  # the literature checks, live through Valency MCP Bond (needs a Valency Hub token)
```

Or open the notebook in Colab: [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tammy357/microscopy-challenge-3.7/blob/main/notebooks/calibrate_mystery_A.ipynb)

The cross-examination needs the repaired twin from the 3.9 repository: build it there with `twin_referee.twin.build`, then
`python -m calib37.crossexam generate --root PATH_TO_IT` and `python -m calib37.crossexam fit`.

## Limits

- Track A's data were made by the same twin we fit with, so the model is exact. Real data would add model error; track B shows some
  of it on real graphene, and the cross-examination shows how much the six gaps we know of would cost.
- The real graphene frames come normalised to 0-1 per frame, and any other processing by their authors is not described. Ratios and
  widths do not depend on that scaling; a sharpening filter, if one was used, would narrow the real columns.
- TEM-view cannot run at 100 kV, so the twin side of track B uses 80 kV stand-ins; two different ones agree.
- The cross-examination's "reality" is our repaired twin, not a microscope. It shows the direction and size of the biases caused by the
  six documented gaps, and only those; it assumes our fixes are right, as the 3.9 audit argues.
- The choice of Cc and dE rests on a uniform prior over the allowed ranges, which is our assumption.
- dVV and dII are not in the list to fit, so we kept the profile's defaults; if the mystery instrument changed them, the focal spread
  still fits the data, but the curve of Cc against dE moves.
- convTEM is the least certain of the nine identifiable parameters; its uncertainty is reported and, on synthetic data, honest.
- Git and log times come from our own machine. The pre-registration was committed at 10:37 UTC on 17 December and the first fit of the
  mystery data started at 10:42; the repository was first pushed to GitHub at 11:03 UTC. The first answer (`d92f655`) came from the
  first version of the pipeline. The synthetic tests then showed the cache trap, and the final answer, fitted again from scratch with a
  fresh twin for every magnification, changed magCal by −9e-5, scanAspect by −6e-5, CsUnc by −0.0002 mm and sourceSize by −0.0002 Å,
  and lowered the misfit of the focal series by about 650 in deviance. Both answers stay in the history.

## How AI was used

Claude (Anthropic, Opus 5.5) wrote the code and the text and ran the fits. Valency MCP found and checked the literature: through the
connector of the Claude session while writing, and through Valency MCP Bond from this repository's own code
(`python -m calib37.sources`). The team chose the challenge and the approach, checked the results, and decided what to claim. Every
number here is computed by the code in this repository from the organisers' data and TEM-view, and `scripts/claims.py` checks the
numbers in this README and the summary against the results.

## Credits and licence

TEM-view and the mystery-A data are by Roberto dos Reis (<https://github.com/Advanced-EM/TEM-view>,
<https://github.com/Advanced-EM/TEM-view-hackathon-2026>), used under the TEM-view hackathon licence. Neither is included here;
`scripts/get_twin.sh` fetches both. The challenge's scorer, `score_profile.py`, is the organisers'. Everything else is under the MIT
licence.
