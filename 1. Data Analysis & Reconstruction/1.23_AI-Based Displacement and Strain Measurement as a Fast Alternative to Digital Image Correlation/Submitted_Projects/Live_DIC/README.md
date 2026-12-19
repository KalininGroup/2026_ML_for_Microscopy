# Live DIC

This submission contains a CPU application for displacement and strain mapping in microscopy. It supports live folder monitoring, replay of existing images, optional affine DIC refinement, confidence screening and opening alerts.

Read [the two-page submission](SEM_Live_Hackathon.pdf) or open the [benchmark results](Results/README.md).

## Quick start on Windows

Extract the ZIP to a writable folder. Open PowerShell in `SEM_Live_Submission`. The app needs 64-bit Python 3.12 with Tk.

```powershell
Set-Location .\SEM_Live
py -0p
```

If the list includes Python 3.12, create the environment with the launcher.

```powershell
py -3.12 -m venv .venv
```

If the launcher reports **No suitable Python runtime found**, use the full path to an existing Python 3.12 interpreter. A Conda environment can have Python 3.12 even when the launcher cannot find it. Replace the example path with the path to your environment.

```powershell
$python312 = 'C:\path\to\your\python312\python.exe'
& $python312 --version
& $python312 -m venv .venv
```

If neither method locates Python 3.12, install [64-bit Python 3.12 with Tk](https://www.python.org/downloads/windows/) or create a Conda environment with Python 3.12 and Tk. Run the dependency installation after environment creation succeeds.

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements-live.txt
```

Package installation needs internet access. The application runs offline on the CPU.

### Open the desktop app

```powershell
.\.venv\Scripts\python.exe -m semlive
```

Choose **Analyze existing images** for a finite sequence or **Monitor folder** for incoming frames. **Load demo** selects a small synthetic sequence. Use **Hybrid DIC (next frame)** to add affine refinement.

### Run the full-resolution example

From the same `SEM_Live` directory, run the eight-frame simulated Inconel sequence with its force and travel data.

```powershell
.\.venv\Scripts\python.exe -m semlive data/inconel --pattern "*.tif" --csv data/inconel/force_displacement.csv --pixel-um 0.0334 --feature 724 586 100 --once --strain-limit 0.12 --fixed-maps
```

Allow time for first-use compilation. Use **Next** or **Play** to step through the processed frames. Frame 014 shows the first opening candidate and frame 020 shows persistent opening.

The application runs locally after installation. Results are saved in new folders under SEM_Live/review/sessions. The full-resolution example includes illustrative force and travel data. The reported acquisition test uses accelerated replay intervals, independent of the simulated test timestamps.

## Contents

- [Application guide](SEM_Live/SEM_LIVE.md) covers controls, input conventions, output fields and limits.
- [Reproduction guide](SEM_Live/REPRODUCE.md) covers command-line use, model training, validation and benchmarks.
- [Data provenance](DATA.md) identifies the example inputs, derived files and external benchmark images.
- **SEM_Live** contains Python source, frozen checkpoints, configuration, tests and example data. **Results** contains the evidence used in the report. SHA256SUMS.txt lists the submitted files.

Treat crack alerts as candidates for visual inspection. A displacement jump can make strain across a gap physically meaningless. The software does not control the testing machine.
