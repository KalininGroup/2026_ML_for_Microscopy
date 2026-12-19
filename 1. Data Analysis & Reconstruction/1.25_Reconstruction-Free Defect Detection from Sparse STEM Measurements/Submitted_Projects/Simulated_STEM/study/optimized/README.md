# Optional 20% physical readers

For a researcher reviewing a sparse WSe₂-like image, both paths fit the lattice from exactly 209,715 measured positions. **Direct** scores those observations. **Completed** fills gaps using the periodic template and local residuals, restores every measured value and then scores the full image. Both return candidate locations for inspection. Neither uses a trained neural model.

The direct implementation saved about 21 ms of warm software time in the paired timing study. Completion also fit the illustrative 100 ms target. **Choose by inspection burden as well as speed.** In the main accuracy study, the direct reader proposed 1,087 extra inspections, 350 of them false. See [the timing and review evidence](EVIDENCE.md) before using either result.

## Run the verified example

Use the parent package's Python environment. The tested versions are Python 3.12.12, NumPy 2.3.5 and SciPy 1.17.0. Only native mode requires a trusted local C++17 compiler. For a separate environment use these commands from this directory. The dependency installation is optional if the exact packages are already present.

~~~sh
WORK="$(mktemp -d)"
python3.12 -m venv "$WORK/env"
. "$WORK/env/bin/activate"
python3 -m pip install -r source/requirements.txt
~~~

The following checks use an analytic drawing. They open no research images and require no network. The drawing produces 132 direct and 131 completed Continuous calls. These are software checks without reference labels.

~~~sh
python3 -IB verify.py
python3 -IB source/read_packet.py demo
python3 -IBS evidence.py --review-ms 30
~~~

To test native processing, run the following in a shell with the same environment. The first command uses a disposable build. The second build is retained in your chosen workspace for packet processing.

~~~sh
WORK="$(mktemp -d)"
python3 -IB verify.py --native
python3 -IB source/build_kernel.py "$WORK/build"
python3 -IB fixture_clock.py --library "$WORK/build"
python3 -IB exercise.py --write-demo "$WORK/example.npy"
python3 -IB ../run.py packet --fraction 20 --field-id 1 --input "$WORK/example.npy" --arm both --library "$WORK/build" --out "$WORK/candidates.json"
~~~

Use only a new build compiled from trusted source. The numerical library receipt detects mismatches. It cannot authenticate third-party code. If compilation is unavailable, keep the WORK assignment, skip both native checks and compilation, create the drawing with `exercise.py` and omit `--library` from the parent packet command. Always use a new output path.

## Use your own measured sample

Start with the parent `run.py packet` command above. Substitute a trusted, 1,024 × 1,024 C-contiguous float32 NumPy file. Each unmeasured pixel must be NaN. Keep finite measured intensities unchanged. Obtain the expected pattern before acquisition using `python3 -IB ../run.py mask --fraction 20 --field-id 1 --out "$WORK/mask.npy"`. Replace 1 with your preassigned unsigned 32-bit identifier. A different identifier cannot be used to reinterpret an arbitrary scan. The optional kernel supports only this 20% pattern.

Read each arm's status. A withheld fit provides no estimate. A valid empty list cannot certify intact material. Reported coordinates are x, y in native pixels, with the upper-left pixel center at (0.5, 0.5). Treat even an issued list as unvalidated if the geometry, contrast sign, camera noise or scale differs materially from the simulation. Check independent intact and affected examples before interpreting unfamiliar data. The frozen cutoffs failed recall on EMSeek.

## Optional series of packets

[Batch processing](batch.py) amortizes interpreter startup. It loads the same source and optional kernel once, and fits each field separately. It assumes local trusted files and a filesystem supporting hard links. Use a CSV with header `field_id,packet` and paths relative to that CSV. Only `.npy` packets are accepted here. The main package also has a CSV route for individual measured inputs.

~~~sh
printf 'field_id,packet\n1,example.npy\n' > "$WORK/series.csv"
python3 -IB batch.py --manifest "$WORK/series.csv" --arm both --library "$WORK/build" --out "$WORK/results.jsonl"
~~~

Each private JSON line gives the input row, identifier, support and measurement hashes, and per-arm status, candidate count, sites and fallback flag when issued. The batch schema omits the parent command's extra list-limit explanation. Use `python3 -IB ../run.py gates --fraction 20` to see those limits. Both 20% readers permit a one-site list in principle. Unsupported fits are retained as withdrawals. A malformed packet aborts the batch before a final file is created. No batch latency or hardware throughput has been established.

[Verification and failure behavior](VERIFICATION.md) · [Pinned source guide](source/START.md) · [Provenance and notices](NOTICE.md)
