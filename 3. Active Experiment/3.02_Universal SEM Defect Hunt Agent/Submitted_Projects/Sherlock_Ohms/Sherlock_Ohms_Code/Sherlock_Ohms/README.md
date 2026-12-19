# Sherlock_Ohms · SEM Defect Hunt

MicHack3 • Challenge 3.2 • December 2026

Our Python solvers drive a virtual scanning electron microscope using images, instrument readouts and controls. Each task has its own detector. The solver searches at low magnification, revisits a candidate, refines focus and estimates either a location or a physical dimension. Coordinates and lengths use meters. The taper task uses radians.

## Start here without an account

Use Python 3.11 in a clean environment. Keep this folder intact. Run the commands from the directory containing this README.

~~~bash
python -m pip install -r requirements.txt
python check_offline.py
~~~

This exercise needs no server or credentials. It tests three focus curves and runs the P5 v2 pipeline against a synthetic short circuit with seed 0. All answer calls go to an in-memory fake client. Look for the three focus checks and the final synthetic verdict. This example tests the software, not competition performance. For additional detector tests run `python tests/test_track_short.py quick`. The optional full specimen archive is not distributed, so the test requiring that capture is skipped.

## Guide to the nine tasks

The P-numbered practice launchers load the corresponding hunt modules. The separate competition scripts preserve other implementations and the versions associated with reported results. Do not run scored launchers as tests.

| Task | Practice entry point | What to inspect |
|---|---|---|
| P1 Loose particle | P1_loose_particle_find.py | Particle ranking and repeated centering. See loose_particle_v5_2_3.py and the alternative loose_particle_v5_3.py. |
| P2 Particle diameter | P2_particle_diameter.py | Profile fitting. The measurement in examples/ comes from particle_diameter_v4_official.py. |
| P3 Cracked pad | P3_pad_crack_proven.py | Segment endpoints and midpoint. P3_pad_crack.py is an alternative. P3_pad_crack_official.py is the separate scored launcher. |
| P4 Open track | P4_track_crack.py | Find discontinuities across M4 wires. Experimental. |
| P5 Short circuit | P5_track_short_v2.py | Find bridges in M3. V2 extends P5_track_short.py and requires a new focus peak after astigmatism correction. |
| P6 Missing pillars | P6_missing_pillars.py | The scored run used missing_pillars_v6.py. V7 and the practice solver provide alternate searches. |
| P7 Unetched film | P7_unetched_film.py | The scored implementation, unetched_film_v2_competition.py, measures intensity crossings along four sides. |
| P8 Electrode gap | P8_gap_particle.py | Find a particle between MEMS fingers. Experimental. |
| P9 Pillar taper | P9_cone_angle.py | Estimate sidewall angle using the known pillar height. Experimental. |

Shared microscope control and image processing live in hunt_common.py, hunt_particle_find.py, fine_focus.py and proposals/. The two chip tasks share asic_nav.py. Some original comments refer to local benchmark folders that are outside this release.

## Optional practice on the hosted twin

Requires authorized server access. Set SEMTWIN_URL and SEMTWIN_KEY privately in your shell. The bundled semtwin client connects to the organizers' service. Standalone competition scripts may use the event URL directly. Never publish keys or raw session logs.

~~~bash
python P5_track_short_v2.py --help
python P5_track_short_v2.py --debug-frames
~~~

The second command starts or resumes a practice session and consumes instrument budget. It does not send an answer. For P5 only, add --submit-practice to allow a single practice answer after all checks pass. V2 defaults to the high-end M4 ordering based on one observed specimen. The optional --layer-order auto tests the other ordering after an empty scan if all four alternating bands are available. Recovery via --resume-here needs the original local P5 practice summary and log from the same active session. Other scripts have different options. Read --help first. Scored modes consume one-shot attempts. No live runs are needed for review.

## Results and limitations

| Task | Reported points | Evidence and interpretation |
|---|---:|---|
| P7 | 948 | Team-reported unetched film score. |
| P6 | 836.71 | See examples/pillars_verdict.json and pillars_timing.json. The server recorded 48.49 seconds and 20 actions just before submission. The local timer included instrument waits. |
| P3 | 772.10 | The official script withheld the answer. After review the operator submitted its unchanged coordinates manually. The included pad images are from a separate practice example. |
| P1 | 771 | Team-reported loose particle result. |

The table describes selected runs, not a leaderboard total. The P2 example estimates 6.884 µm. No scored verdict is claimed for that example. On P5 the original live practice submission failed sharpness even with a 7 nm lock spread. The revised algorithm passed an offline example. Its live accuracy is unverified. No official success is claimed here for P4, P5, P8 or P9. New specimens, charging and uncertain layer order can change outcomes.

## Sources and contributions

* Team Sherlock_Ohms combined its Python solvers and shared teammate handoff with AI-assisted coding, debugging and writing. The handoff supplied the common control routines, task implementations, test fixtures and procedural simulator. Team iterations included the particle and metalens routines, scored P3 wrapper and P5 focus recovery. These are rule-based image-processing workflows. They do not require trained weights.
* Existing external software used during the hackathon includes [Virtual SEM and the semtwin Python client](https://github.com/daguiam/semtwin-hackathon) by Diogo Aguiam and Joana Santos, INL. We used the organizers' examples for particle localization and column alignment. The included semtwin client is unmodified. See AUTHORS.md, NOTICE and LICENSE for the original credits and CeCILL-B terms.
* Images and measurements in examples/ and tests/data/ come from the virtual instrument and team runs. The synthetic test uses the team's local test fixtures. Python dependencies are listed in requirements.txt. The hosted simulator and hidden sample definitions are not included.
