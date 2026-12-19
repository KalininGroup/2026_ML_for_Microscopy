# Hackathon 3.5 | Windows PowerShell
Use Python 3.12 and uv. From a fresh directory containing scan.py and requirements-lock.txt run

```powershell
git submodule update --init --recursive
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements-lock.txt
.venv/Scripts/python.exe src/scan.py --demo
curl.exe -fL --retry 3 https://zenodo.org/records/25105350/files/CoPc_Current_FrequencyShift_clean.h5 -o TipVoxel/CoPc_Current_FrequencyShift_clean.h5
.venv/Scripts/python.exe src/scan.py
```

The real scan checks the dataset SHA256 against the upstream README. The demo uses the upstream synthetic test fixture. CSV row 0 is reset. Rows 1–32 are dynamic measurements at the XY centre, moving from high to low relative Z. PNG plots omit reset. These curves are signals, not potential energy. The spacing is for a smoke test only. Use unique file names for later experiments.

Optional viewer with Tk installed

```powershell
.venv/Scripts/python.exe TipVoxel/TipVoxel_1_1.py
```

