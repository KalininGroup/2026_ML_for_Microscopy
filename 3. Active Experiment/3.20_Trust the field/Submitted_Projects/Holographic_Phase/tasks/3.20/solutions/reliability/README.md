# Trust the field · offline replay

Open **replay.ipynb** with this folder as the working directory. It contains executed outputs, one live simulated acquisition, two indistinguishable truths, uncertainty maps, error and cost tables, and historical magnetite checks. No external service, model, installation or microscope is used.

## Independent audit

Run `python3 -B check_review.py` on the saved review rows. The reference rule reduced wrong accepts but increased gradient error. Rebuild before regenerating plots from the large arrays. The executed notebook and saved checks use the included summaries and images.

## Reproduction

Use an existing Python environment. Tested on Karla with Python 3.12, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2. The notebook used ipykernel 7.4.0, nbformat 5.11.1 and nbclient 0.11.0. Use a new absolute output directory on each run. Run commands from the package directory.

| Action | Command |
|---|---|
| Check shipped evidence only | `python3 -B test_saved.py "$PWD/saved"` |
| Rebuild both synthetic panels, checks and figures | `python3 -B run_all.py /absolute/new/output` |
| Include optional magnetite data on their original host | `python3 -B run_all.py /absolute/new/output --raw /absolute/dm4/folder` |
| Use exact historical Fourier crops instead | `python3 -B run_all.py /absolute/new/output --cache /absolute/crop/folder` |
| Run one policy on fresh synthetic observations | `python3 -B replay.py /absolute/new/panel --seed 950200 --arm online` |

The notebook reads the included saved folder for the two tables and graphics. The command-line replay writes a separate copy. Each numbered folder contains history.json (observations by look), truth.json (evaluator only), one JSON per arm (rows and summary) and, after a rebuild, compressed arrays for selected examples. NPZ inputs use numeric arrays with pickle disabled. The optional raw files are stack_obj_minus.dm4 and stack_ref_minus.dm4. Cached alternatives are offset1.npz and offset16.npz. The adapter verifies hashes before reading. No experimental images are bundled.

## Read the comparison

- Organizer CPU reconstruction and synthetic generator from [Trust the field](https://github.com/DL4EM/michack3-trustworthy-holography), Bashir Kazimi and contributors, MIT, under holo_challenge with its license. Custom stress panels, no official split or leaderboard score.
- Each panel has 96 distinct seeds. Each set of 12 count/visibility profiles occurs three times clean, twice with persistent reference bias, and once each with drift, a shared benign background change and invisible bias. Time gaps range from 1 to 4 arbitrary units. Only drift depends on elapsed time. All variants use independent Poisson object and reference exposures. Equal frame count on the same scenes is a cost proxy. No physical dose calibration.
- Radius 8, 128-square grid, carrier (0, 28), global mean removed. The right minus left central measurement uses rows 42 through 84 and columns 80 through 111 versus 16 through 47. Phase and vector-gradient errors exclude an eight-pixel border. Scalar intervals use the starter's Student t rule with three scheduled looks. Width means the full interval. Nominal 95% assumes independent repeats with no systematic bias. Observed coverage can be much lower.
- **Batch comparison** uses identical 16-pair maps. Time takes the shortest elapsed durations. Noise prioritizes visibility then interval half-width. Reference prioritizes visibility then half-width plus the excess reference deviation above 1.96 reference standard errors. All three keep half of each batch. This quota is an evaluation device and can force unsafe accepts. The matched rankings are compared on scalar wrong accepts. Map error over all scenes is identical by construction. The accepted map and gradient errors for reference were higher than noise on both panels.
- **Online comparison** uses independent pairs at 4, 8 and 16. Call `policy.acquire(Replay(objects, references), calibrated=True)` only under the simulated nominal vacuum assumption. Without it the default flags unknown shared bias. The reference check uses the known nominal vacuum rectangle difference from the simulator, with zero extra exposures. It flags visibility below 0.08 or reference deviation above 0.03 rad plus 1.96 standard errors. It accepts if the ranking statistic is at most 0.03 rad. Otherwise reacquire to the next look, then flag at 16. The statistic is heuristic. The gate uses current pairs only. Stored later looks support fixed controls. Accepted costs and rejected costs both count.
- **Counterexample** adds the same smooth term to the true signal and reference mismatch while removing it from the common background. Neither recorded channel changes. The alternate scalar differs by more than twice tolerance. Every accepted invisible case failed. The online gate also rejected all 24 benign common changes. A calibrated reference assumption is essential and cannot be established by this replay.
- **Repeatability** uses [magnetite stacks, Zenodo 21108532](https://zenodo.org/records/21108532). Historical windows 1–14 and 16–29 share 13 of 14 frames with the corresponding earlier investigations. No new specimen. Each schedule splits the same data into two disjoint seven-pair bursts at equal cost. Prior focus5 code supplies piston alignment, linear velocity fitting and nearest-frame extrapolation. Guarded uses nearest only for a one-sided burst and piston for bracketed times. The 193 grid, cosine radius 64 and 115-square crop stay fixed. Report wrapped phase disagreement and component gradient disagreement per grid step. Compare balanced values against 105% of piston and blocked gradient against 100%. Linear motion passes both windows and is the simpler control. No transfer of the synthetic prior, absolute accuracy claim or magnetic field estimate.

All generated results are conditional on this scene distribution. Inspect the by_mode and accepted statistics before using an aggregate. A scalar improvement can coexist with worse map error and narrower scene coverage.
