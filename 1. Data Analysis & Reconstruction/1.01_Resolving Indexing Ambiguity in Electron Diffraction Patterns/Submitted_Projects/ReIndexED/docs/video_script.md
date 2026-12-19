# Video script (about 2 minutes)

Screen recording plus voice. Times are cumulative.

**0:00–0:15 · The problem**
Show a diffraction frame, then the cell parameters.
> "Aspirin's a and c axes differ by 0.3 %. Every electron diffraction frame can be indexed two ways, (h,k,l) or (l,−k,h), and the spots land within half a pixel. Geometry can't decide. Merge the wrong way and you mix two different intensity sets."

**0:15–0:30 · No hard-coding**
Run `reindexed pseudosym`.
> "ReIndexED finds the ambiguity itself, from the cell metric alone: it searches integer matrices that almost preserve the metric. It finds T, with distortion 0.0026, and the exact 2/m lattice symmetry."

**0:30–0:55 · The pipeline**
Show `docs/architecture.svg`.
> "Eight layers. Quality gate, then fast geometric indexing with a precession model. Poisson maximum-likelihood integration at every predicted reflection gives two to three times more usable reflections from the same detector. Then the key step: each frame picks the labelling whose intensities agree best with the merge of all other frames, with EM, Wilson normalisation and a bootstrap stability for every decision."

**0:55–1:20 · Run it**
Run `reindexed run data/frames -o aspirin.hkl --report report`, then open `report/report.md` and `summary.png`.
> "One command, one HKLF 4 file, and a report: CC½ per shell, completeness, and a flag on every frame we should not trust."

**1:20–1:35 · Same microscope, more signal (show `report/feedback.png`)**
> "We also read the instrument from the data. Integrating at predicted positions gives two and a half times the usable reflections, and profile fitting needs about half the electron dose for the same precision: less beam damage for aspirin. The report tells the operator the corrected camera constant, the lens ellipticity, how far the beam moves between frames, and that a 1.5-degree precession would more than double the reflections per frame. We checked it by injecting known errors into simulated frames: it recovers them."

**1:35–1:45 · Proof with a known answer**
Run `reindexed demo` and show its JSON output.
> "On simulated data with heavy dynamical noise, 97 to 99 % of frames get the right labelling; the uncertain ones are flagged and left out."

**1:45–1:55 · Claude agent**
Run `reindexed agent …` and show `agent_review.md`.
> "A Claude agent re-runs weak frames, removes unreliable ones with a reason, and writes the review, ending with advice for the microscope operator."

**1:55–2:00 · Close**
> "ReIndexED: only the metric, physics-aware, honest about uncertainty. Open source on GitHub."
