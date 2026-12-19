# Running and reproducing Live DIC

Run commands from this SEM_Live folder using the 64-bit Python 3.12 environment from the [quick start](../README.md). The examples use `python` from that environment. In PowerShell, you can invoke `.\.venv\Scripts\python.exe` directly or activate the environment before running the examples. The desktop needs Tk. Model inference runs on CPU.

## Inference and verification

```
python -m semlive
python -m semlive data/sem_demo --once --headless --snapshots
python -m semlive data/inconel --once --csv data/inconel/force_displacement.csv --feature 724 586 100 --pixel-um 0.0334 --fixed-maps --strain-limit 0.12
python -m unittest discover -s semlive -t . -p "test_*.py"
python -m semlive.smoke
```

The smoke test needs a desktop. It exercises setup, rendering, playback, export and hybrid switching. The inference code is in semlive, s1, q3 and strain_maps. The b2, b3, q2 and m6 packages contain shared helpers used by the final models.

## Speed and accuracy

```
python benchmark_three.py
python benchmark_three.py --control
python summarize_three.py
python benchmark_fast_s1.py
python audit_fast_rate.py
```

The first command compares CNN, CNN plus affine DIC and direct affine DIC. The control adds Lucas-Kanade initialization. The first three commands write runs.csv, control.csv, summary.csv and tables.md under review/fast_s1/three. The 512 × 512 and 2048 × 1536 known-motion cases run with the included public crop. Optional experimental pairs add the real-data rows and complete figure. To reproduce the four-thread solver test set OPENBLAS_NUM_THREADS to 1, MKL_NUM_THREADS to 4 and OMP_NUM_THREADS to 4 before launching Python. Close other compute-intensive programs. The paired test writes review/fast_s1/pairs.csv. The live test uses the default desktop environment and records acquisition-to-display timings at 4 s and 1 s intervals. Rerunning the solver scripts replaces generated CSVs. The submitted measurements remain separate in ../Results.

For the optional experimental rows, put the original, unmodified files in an AI_DIC subfolder here or set AI_DIC_DIR to the directory containing them. These images are only needed for reproducing the experimental results.

- Referenz 2500 oben.bmp and Test 78k oben2500.bmp
- Referenz oben.tif and Test 1634N oben.tif

## Training from synthetic images

No training is needed for use. Train in a separate copy because these programs replace checkpoints and generate large intermediate arrays. Install requirements-training.txt with pip. The stages below run from the project directory in dependency order. Hardware and library differences can change fitted weights.

```
python train_metric.py --device cpu
python train_motion.py
python -m s1.train
python -m s1.confidence
python -m q2.train
python -m q3.train
python -m q3.check
python train_visual.py
python fit_checked.py
```

The first two programs train the coarse descriptor and displacement updates. The S1 stage trains the three spatial corrections. Its optional confidence head is retained for comparison. Q2 generates the training and calibration inputs reused by Q3. The Q3 check evaluates defect detection on synthetic pairs. The final two scripts train the separate image detector and optional affine-agreement confidence model. Keep corresponding S1 and Q3 weights together. The application verifies their signatures.

## Additional experiments

- python simulate_inconel.py generates all 36 simulated frames, ground truth and force CSV under review/generated_inconel. This uses the bundled public reference.
- python -m semlive.series50 creates a separate 50-frame synthetic experiment under data/SEM_50. Use a fresh destination.
- python -m semlive.benchmark runs synthetic deformation and imaging-condition checks.
- python -m semlive.rate --hz 1 --count 12 measures desktop replay latency for the small demo.
