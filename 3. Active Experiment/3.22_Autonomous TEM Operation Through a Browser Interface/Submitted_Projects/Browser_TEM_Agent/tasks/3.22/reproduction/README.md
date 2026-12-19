# 3.22 · Check the virtual microscope

Both feedback controllers finished 5/5 matched starts. Automatic review verified nine complete sequences. A separate frame review confirmed the tenth. The 14 starts also include three interrupted sessions and one pilot timeout.

## Check the saved result

From the repository root with Python 3.10 or later, run

```sh
python3 -B tools/reproduce.py 3.22 --details
```

## Run with inputs

Follow the [isolated setup](../../../REPRODUCIBILITY.md#isolated-setup) for this task first. Run the following in the copied reproduction folder.

Use Linux, Python 3.12, NumPy 2.5.5, opencv-python-headless 5.1.0.95, Pillow 13.0.0 and Tesseract with English. To check a recorded endpoint, supply unscaled 1280 × 800 PNGs. Manually certify a separate reference showing −60 nm and both goals checked on the same display.

```sh
python3 code/replay.py --reference certified.png stale.png restored.png
```

Expect `verified` false at −30 nm even with 2/2 showing, then true at −60 nm. The checker reads the two marks, goal total and signed focus independently. A passing endpoint alone cannot establish intermediate steps.

For a complete set of archived runs, use `python3 code/check_sequence.py /absolute/path/to/runs`. It reads six numbered screenshots per directory in order from `p1-candidate` and `p1-revised` through pair 5. The expected stages are the start, wrong turn, joint confirmation, stale report, restoration and endpoint. It rereads signed focus and goals from the screen without using the action log.

### Optional simulator run

Install Xvfb, xauth, xdotool, Mesa and Chromium. Run as an ordinary Linux user. Each command opens the [public gold simulator](https://cab-ucf.github.io/tem/#03-au-hrtem) on a fresh isolated virtual display. The wrapper saves a private browser profile, screenshots, trace and `result.json`. Keep that output outside Git. Set CHROME to the browser executable if needed.

```sh
bash run.sh candidate v4 -20
mkdir templates
cp v4/02-intensity-row.png v4/03-reset-goals.png v4/05-reset-focus.png templates/
bash run.sh revised revision -20
```

Check the three template labels visually before using them. Fresh templates are a new calibration. The original comparison used previously captured templates. Repeat with fresh output directories for +35, +45, −100 and +60 nm, omitting plus signs. The revised controller locates panel labels and waits for stable readings. Screen layout, fonts and the live simulator can change.

## Verification scope

Tesseract 5.3.4 read the expected values at all 60 screenshot checkpoints, including the +65 nm wrong turn the original automatic video check missed. Screen checks cannot verify continuity between captures. The portable launcher has not been tested against a new live session. The original recordings and templates remain outside Git.
