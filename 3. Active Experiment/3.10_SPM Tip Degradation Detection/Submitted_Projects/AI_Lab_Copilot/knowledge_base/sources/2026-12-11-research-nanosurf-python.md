# Source summary: Nanosurf Python tooling

- Origin: web research by a Claude subagent, accessed 2026-12-11. Secondary summary;
  claims are Not verified by us unless stated. Items the agent itself marked unverified are flagged.

Bottom line: Nanosurf's v1.9 library overview names Naio among the classic control software scriptable from
Python via COM (`nsf.SPM()`), provided the "Scripting Interface" option is activated. Hackathon site lists
Nanosurf only as sponsor and site; challenges published 2026-12-14.

## Packages (Nanosurf AG, MIT)

| Package | Version | Python | Purpose |
|---|---|---|---|
| `nanosurf` | 2.0.7 (2026-09-07) | >=3.10,<3.15 | Meta-package pinning the three below |
| `nanosurf-core` | 2.0.7 | same | Control API; Windows deps `pywin32`, `lupa` |
| `nanosurf-utils` | 2.0.7 | same | Data handling, device drivers, plotting (PySide6, pyqtgraph) |
| `nanosurf-apps` | 2.0.7 | not checked | Example scripts for Studio / MobileS |
| `NSFopen` | 2.5.1 (2026-12-04) | >=3.9 | Read and analyse `.nid` / `.nhf` |

- 2.x: instrument control Windows only; data reading cross-platform. https://pypi.org/pypi/nanosurf/json
- Last 1.x release: 1.14.1 (2026-06-24). https://pypi.org/pypi/nanosurf/1.14.1/json
- NSFopen deps: numpy, scipy, pandas, h5py, matplotlib. https://pypi.org/pypi/NSFopen/json
- No public source repo found for the packages (https://github.com/nanosurf has one empty repo).

## Instrument control
- Mechanism: control software runs a COM Automation Server. https://www.nanosurf.com/en/nanosurf-python-scripting-interface
- v1.9 docs: "SPM" interface implemented in classic software "(Naio, Easyscan2, C3000, Core, CX software)" via
  `nsf.SPM()`; Studio uses `nsf.Studio()`. https://www.nanosurf.com/hubfs/downloads/Nanosurf_Python_Library_Overview.pdf (slide 9; agent read slides 1-14 of 28)
- v2.0.7 docs name only Studio and MobileS; code comment says `SPM()` auto-detects "MobileS, C3000, CoreAFM, CX, etc".
  Naio not named: 2.x support for Naio unverified. Fallback `nanosurf<2`.
- Requirement: control software with "Scripting Interface" option activated. Docs silent on whether this is a paid
  option for Naio.
- Naio software download: `Setup_Naio_v3100.exe`. https://nanosurf.com/en/software/naio
- Controllable (generic): imaging mode, cantilever, image parameters, PID, frequency search, approach, scan start, saving.
- Docs silent on STM-specific control, spectroscopy, live data readout on Naio. Authority: Script Programmers Manual
  inside the control software (Help -> Manuals); not read.

## File formats
- Naio (classic) software writes `.nid`; Studio writes `.nhf`.
- Readers: `NSFopen.read.read()` (both); `NIDFileReader` / `NHFFileReader` in `nanosurf`; Gwyddion (both, read-only,
  https://gwyddion.net/documentation/user-guide-en/file-formats.html); SurfaceTopography (`.nid`).
  pySPM, afmformats: not verified.

## Code from the docs

Classic software, 1.x API:
```python
import nanosurf as nsf
spm = nsf.SPM()
if spm.is_connected():
    obj_approach = spm.application.Approach
    obj_approach.ApproachSpeed = 10.0
    obj_approach.Start()
```
In 2.x the class moved to `nanosurf.com_proxy.SPM` (exact names unverified).

```python
from NSFopen.read import read
afm = read('filename.nid')  # or .nhf
afm.data['Image']['Forward']['Z-Axis']  # SI units
afm.param
```

## Hackathon site
- Dates 15-17 Dec 2026; challenges and Miro access released 14 Dec. No Nanosurf challenge, prize or simulator
  mentioned (https://kaliningroup.github.io/mic_hackathon_3/sponsors/). No required tooling; Slack, Miro, Zoom.

## To check on the instrument PCs
1. Is the Naio software's scripting option active; is the Script Programmers Manual under Help?
2. Does `nanosurf` 2.0.7 detect Naio, or is 1.14.1 needed?
3. Can scripts drive the Naio simulation mode (see [digital twins](2026-12-11-research-digital-twins.md))?

## Update 2026-12-16 (read by us in the packages and the manual)

- Script Programmers Manual is public: https://www.nanosurf.com/hubfs/downloads/Script%20Programmers%20Manual.pdf (2022).
  The Naio software on PC Tim brings the 2020 edition (`Help/Manuals`). Both document `Scan` (start, pause, stop,
  `Scantime`, `Currentline`, `GetLine`), `ZController` (gains, setpoint) and `Application.Simulation`, a simulated microscope.
- The class `SPM` (both versions list `Naio` as a program name): `nanosurf.SPM` in 1.14.1, `nanosurf.com_proxy.SPM` in 2.0.7.
  `nanosurf-core` 2.0.7 installs and imports on Windows without the instrument software.
- Adapter for the scan co-pilot: `copilot/mcp/nanosurf_world.py`. Checked against a fake only; open points U1 to U8 in its header.
- Tried on PC Tim (Naio software 3.10.0.36, no instrument): it starts in simulation mode by itself, and `nanosurf-core` 2.0.7
  attaches to it. The scripting option is NOT active there, so `Scan`, `ZController` and the others are `None`: no script can scan,
  not even the simulated microscope. After closing its window the process stayed for over 10 minutes and had to be ended.
