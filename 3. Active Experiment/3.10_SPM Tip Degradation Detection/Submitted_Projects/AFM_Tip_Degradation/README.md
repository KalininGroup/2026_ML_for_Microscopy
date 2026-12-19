# Challenge 3.10 · AFM tip degradation

The detector processes one trace and retrace pair at a time. The console shows how a tip alert can guide a simulated atomic force microscopy (AFM) scan. The blind evaluation runs the same detector on recorded scans, without rescanning.

## Setup

Extract this archive into its own folder. Keep the **public participant kit** for the console and the **blind-test kit** for the CSV in separate folders.

The kits supply the simulator, scan data and evaluation tools. Les Fortiches supplies the console, detector and trained model weights. Inference runs on the CPU.

Use the official kit environment or a dedicated CPython 3.12.16 virtual environment. For the latter, run the following command from the folder containing this README.

```sh
python -m pip install -r requirements-app.txt
```

## Run a simulated scan

From the folder containing this README, point `--kit` to the public kit folder containing `code/simulator/`.

```sh
python run_afm.py --kit /path/to/public-kit
```

Keep the terminal open. To open the browser yourself, append `--no-browser --port 8731` and visit [127.0.0.1:8731](http://127.0.0.1:8731/).

Choose a surface and tip condition, then start the scan. The simulator precomputes the image. The detector receives only the rows acquired so far.

With automatic rescanning enabled, the first alert triggers a 90° scan of the same surface with the tip held in its current state. The console compares the overlapping rows after removing the median height offset. If the root mean square (RMS) difference exceeds the experimental tolerance in nanometres, the scan pauses for review. You can resume it manually. Otherwise, acquisition continues automatically.

The first alert marks a suspected change. The detector assigns the final class and reconstructs the surface after the last line. Interpret the estimated effective tip radius for gradual blunting and abrupt fracture only.

### Inspect a scan

Select a line on either map or the score plot to inspect its degradation score. Jump to the first alert and step through nearby lines to see how the score changed. Once the scan finishes, jump to the simulated onset and compare the two positions. Line numbering starts at zero and ends at 1,023.

## Detecting gradual blunting and double tips

Three recurrent networks track changes in surface profiles. They trigger an alert when their combined evidence exceeds 2.16 for blunting or 1.93 for a double tip in two consecutive 16-line blocks.

We used the [50 public validation scans](validation/public.csv) during development. After freezing the detector, we compared the original and extended detectors on [600 new simulations](validation/simulation.json) and checked false alarms on 180 additional clean scans.

## Reproduce the blind predictions

Copy only `code/fortiches/` into the blind-test kit’s `code/` directory, alongside `evaluation/`. Run the following command from the blind-test kit root.

```sh
python code/evaluation/blind_submit.py --detector fortiches:Detector --tau 0.5000000000000001 --out replay.csv
```

Keep the threshold at full precision. The detector can report exactly 0.5 for an unconfirmed signal, and the evaluator triggers at or above the threshold. Compare `replay.csv` with the supplied `predictions.csv` by `scan_id`, checking `degraded`, `onset_line` and `predicted_class` for all 50 scans.

## How Valency MCP informed the reconstruction test

We used Valency Bond’s literature search to find a [study of blind tip reconstruction](https://doi.org/10.1038/s41598-022-27057-2). Its use of morphological opening suggested a way to check whether the measured image supported our correction for a flattened tip. We tested a rule of our own. If the mean squared opening error after suspected damage was at least half the earlier value, we halved the correction.

On [72 simulated scans](validation/valency.csv) with 48 fractures and 24 double tips, the mean post-damage surface root mean square error (RMSE) rose from 1.879 to 1.885 nm. Six reconstructions improved, six worsened and 60 were unchanged. We retained the original reconstruction. The detector and blind predictions were unchanged.

We had previously explored this simulation panel, so these results are descriptive. The trial added a consistency check to the original computation. A blank ratio in the table means the check did not apply.
