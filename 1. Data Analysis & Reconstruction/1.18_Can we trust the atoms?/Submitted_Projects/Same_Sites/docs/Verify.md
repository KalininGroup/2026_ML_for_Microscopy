# Checking the results offline

Rohitdutt Pujari · challenge 1.18 · [Front page](../README.md) · [Study index](../studies/README.md)

`python verify.py --quick` runs only `check.py` and the app self-test (under half a minute). `python verify.py` at the repository root runs all sixteen commands below in order and stops at the first failure. `python verify.py --all` adds the slower checks listed at the end. Install the root `requirements.txt` first. Several checks compare rebuilt tables byte for byte and can fail with other NumPy or SciPy versions.

From the repository root, offline, with Python 3.12 or later. The first command needs only the standard library. The rest need NumPy and SciPy. `studies/evidence-118/verify.py` also needs Matplotlib, and the app self-test needs Matplotlib and Pillow. On the development laptop `studies/rule-118/control.py` takes about two and a half minutes, `studies/ranking-118/verify.py` about four minutes, because it repeats 10,000 resamples, `studies/ranking-frames-118/verify.py` under half a minute, and the other commands under two minutes together. A second machine needed over seven minutes for `control.py`.

```sh
python -I -B check.py
python -E -B studies/rule-118/control.py
python -E -B studies/evidence-118/verify.py
python -E -B studies/convergence-118/verify.py
python -E -B studies/repeat-118/verify.py
python -E -B studies/repeat-118/stress/verify.py
python -E -B studies/ranking-118/verify.py
python -E -B studies/ranking-frames-118/verify.py
python -E -B studies/equivalence-118/verify.py
python -E -B studies/method-118/verify.py
python -E -B studies/ensemble-118/verify.py
python -E -B studies/score-118/verify.py
python -E -B studies/wide-118/verify.py
python -E -B studies/wide-118/held_verify.py
python -E -B studies/judge-118/verify.py
python -E -B studies/app-118/app.py --selftest
```

`check.py` verifies 494 file hashes and the archived counts, 32 losses over ten frames and seven on frame 4. The others reproduce the cutoff equivalence, the evidence tables, the convergence and defocus results, the repeated-scan tables, the ranking results, the cutoff-rule test and the ensemble test from saved files. The ensemble check does not need PyTorch. `studies/physics-118/verify.py` recomputes the thermal study from its saved planes and takes about two minutes more. None of them needs abTEM or a GPU. The verifiers rebuild their result files in place and compare them with the stored ones, so run them in a copy if the folder must stay untouched. `studies/rule-118/control.py` recomputes and prints the equivalence counts. It does not fail when an image falls outside the equivalence.

To run the app:

```sh
pip install -r studies/app-118/requirements.txt
streamlit run studies/app-118/app.py
```

Use `check.py` in a checkout, not `studies/benchmark/verify.py`. That script expects the unzipped package, where `predictions.csv` is stored uncompressed. The repository keeps `predictions.csv.gz`, and `check.py` unpacks it into a temporary copy, confirms its hash and runs the same script there.

## The slower checks

```sh
python -E -B studies/physics-118/verify.py
python -E -B studies/trust-118/verify.py
python -E -B studies/denoisers-118/verify.py
python -E -B studies/smoothing-118/verify.py
python -E -B studies/uncertainty/verify.py
python -E -B studies/trust-118/app.py --selftest
```

## The results notebook

`Results.ipynb` at the repository root follows the challenge brief section by section. It reads the saved result files, including tables of the archived benchmark, and asserts each headline number. It scores nothing again, and `verify.py` does not run it. It runs offline in a local checkout, or in [Google Colab](https://colab.research.google.com/github/rdpujari/same-sites/blob/main/Results.ipynb), where it fetches the small saved result files from this repository. Local execution needs Jupyter in addition to the pinned packages:

```
jupyter nbconvert --to notebook --execute Results.ipynb --output executed.ipynb
```

## Frame numbers

Frames are numbered from 1 here and in the apps. The archived benchmark, its viewer, `check.py` and the video count from 0. Their "frame 03" is frame 4 here, file `particlelocseg-experimental-00003-original`. The archived files are hash-locked, so they keep their numbering.
