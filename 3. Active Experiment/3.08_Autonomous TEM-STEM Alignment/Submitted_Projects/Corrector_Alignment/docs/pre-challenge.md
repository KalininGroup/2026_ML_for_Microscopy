# Notes and toolkit from before the challenge

Kept for the record; not part of the 3.8 entry.

## Toolkit (mickit)

Tools for Microscopy Hackathon 3 (Dec 15-17, 2026): clients for the DTMicroscope AFM and STEM digital
twins, a Claude agent loop that drives them, a Gaussian process loop for choosing measurements, and the
usual image and spectrum analysis.

### Setup

```
git clone --depth 1 https://github.com/pycroscopy/DTMicroscope.git vendor/DTMicroscope
uv sync --python 3.12
```

The agent needs Anthropic credentials: `ant auth login`, or set `ANTHROPIC_API_KEY`.
The model defaults to `claude-opus-5-5`; set `MIC_MODEL` to change it.

### Run

```
uv run python examples/afm_pid_bo.py     # tune AFM feedback gain, ~10 s
uv run python examples/stem_active.py    # sparse EELS mapping, ~4 min
uv run python examples/agent_afm.py      # Claude tunes the AFM, needs credentials
```

`mickit.scope.AFM()` and `STEM()` start their Pyro5 servers if nothing is listening on 9092 / 9091.
The `run_server_afm` and `run_server_stem` commands from the package call `nohup` and don't work on Windows.

### Pieces

- `mickit/scope.py`: `AFM.scan`, `line`, `path`, `go_to`, `spectrum`; `STEM.spectrum(i, j)`, `image`, `energy`,
  `full_cube` (ground truth, for scoring only). The twin applies only the first artifact you pass, so PID
  error and tip blunting can't be combined. Numpy scalars break Pyro's serializer; the wrapper casts to float.
- `mickit/agent.py`: `run_agent(task, tools)` with a manual tool loop, adaptive thinking, and server-side refusal
  fallback. Each tool returns text plus PNGs, and every call goes to `runs/<time>-<name>/log.jsonl` with
  the images saved next to it. `afm_tools` and `stem_tools` are ready-made sets; new tools are a dict with
  `name`, `description`, `input_schema`, `fn`.
- `mickit/bo.py`: `run(f, candidates)` with EI, UCB, or pure uncertainty (`kind="std"`) over a list of
  candidate points. The candidates can be parameter values or per-pixel feature vectors.
- `mickit/analysis.py`: plane and line leveling, FFT, denoising, atom and peak finding with
  center-of-mass refinement, Otsu and k-means segmentation, particle sizes, PCA and NMF unmixing,
  and spectrum clustering.
- `video/`: the lecture video engine (copied from the CHEM 522 Quiz 5 build, which has the `F(name)` figure block). `figs.py` writes run figures to `video/assets/fig_*.png`, `h1.py` is the draft script. In PowerShell from `video/`: `$env:VID="h1"`, then `uv run --no-project --with edge-tts --with numpy --with imageio-ffmpeg --with matplotlib --with pillow --with fonttools python tts.py`, then the same with `render.py check`, `render.py stills`, `render.py full h1.mp4`. Voice is en-US-GuyNeural.

### Results so far

AFM feedback gain (`runs/afm_pid_bo.png`): BO over log(I) from 0.2 to 60 found I = 21.8 with a trace/retrace
mismatch of 1.48 nm in 11 evaluations, matching a 15-point grid. Low gain blurs the image and smears
features along the fast axis. Above I of about 30 the mismatch climbs to 8 nm at I = 60 (oscillation).

STEM EELS (`runs/stem_active.png`), 232 of 4650 spectra (5%), normalized RMSE of the PC1 map:

| sampling | features | RMSE |
|---|---|---|
| GP uncertainty | 7x7 HAADF patch PCA + position | 0.54 |
| random | 7x7 HAADF patch PCA + position | 0.49 |
| random | position only | 0.93 |

The free HAADF image carries the structure, and pure uncertainty sampling didn't beat random once the
features were there. An acquisition aimed at the actual target (edges, one phase) is the next thing to try.

## EDMORE (TEM and SEM twins)

Installed from the v0.4.0 GitHub release (Windows installer, unsigned, SHA-256 matched the release digest)
to `%LOCALAPPDATA%\Programs\Microscopy Hackathon 3`. Start it from the Start menu. The first launch took about
2.5 minutes before the twins answered. Ports: TEM MCP 8000, SEM MCP 8001, TEM AutoScript API 7524,
SEM API 8300, workbenches 8780 and 8320.

`mickit/edmore.py`: `call(SEM, "acquire_image")` returns (text, [png bytes]), `get` parses the JSON, and
`tools(SEM)` / `tools(TEM)` turns every MCP tool into a `run_agent` tool. The answer tools
(`ground_truth`, `twin_ground_truth`, `column_physics`, `new_misalignment`, `twin_randomize`) are kept away
from the agent, and `sem_error()` uses them to score a run.

```
uv run python examples/sem_align_baseline.py      # built-in autoalign on 3 random misalignments
uv run python examples/agent_sem_align.py 2       # Claude aligns seed 2, scored before/after
```

SEM alignment so far: on seeds 1-3 the twin's own `align` reported every step "ok" at 20 kx and changed
nothing, with stigmator errors of 3.2-8.4 % and aperture errors of 5.8-11.2 % left in. Setting the
ground-truth values shrinks the probe blur (PSF sigma) from 8.4 to 6.6 nm, but a plain gradient sharpness
score on single frames is too noisy to see that at 20-200 kx. A measurement that can see a ~20 % blur
change is the open problem here.

Claude Code can also use the twins directly:
`claude mcp add --transport http sem_twin http://127.0.0.1:8001/mcp` (and `tem_twin` on 8000).

## Other twins for this year

**TEM-view** (Roberto dos Reis, Northwestern). Cloned to `vendor/TEM-view`; the `temview` package is installed
editable in the kit's venv. The headless backend runs the simulator's JavaScript in Node.js 20+ (v26 installed).
License is PolyForm Noncommercial (fine for the hackathon). Set `$env:PYTHONUTF8 = "1"` before using it:
`temview` reads Node's output in the Windows codepage and crashes on the first "Å" otherwise. With that set,
its test suite passes (24 passed, 1 skipped).

```python
import temview as tv
with tv.connect() as tem:                      # headless; "live" drives an open browser exhibit on port 8790
    tem.set(mode="stem", specimen="sto", kV=300, corrector=True, detector="haadf")
    a = tem.acquire()                          # a.image, a.calibration, a.meta, a.save("x.npz")
    tem.challenge("tem-focus-stig", seed=1)    # hidden misalignment; also "corrector-ronch"
    ...                                        # algorithm may use state/acquire/analyze only
    print(tem.score()); tem.end_challenge()    # score() and reveal() only after it finishes
```

Their own autofocus/stig example scores 93-94 on seeds 1-8, and reproduces here. The MCP server
(`vendor/TEM-view/tools/temview-mcp/server.mjs`, npm packages installed) has 10 tools; `mickit/tem.py` hands the
two headless ones (`simulate`, `footprint`) to `run_agent`, and the `exhibit_*` ones need the browser exhibit
connected. Their `node test.mjs` fails on Windows because it builds the server path as `/C:/...`; the server
itself is fine.

**Virtual SEM** (Aguiam and Santos, INL). REST API at https://virtual-sem-hackathon.bracara-photonics.com/v1,
client in `mickit/vsem.py` (their `semtwin` package points at a GitHub repo that isn't public yet).
Registration needs an invite, so no key yet; competitions listed are `sem-defect-hunt` and
`universal-sem-metrology`. Scored challenges hide the ground truth and grade each `submit`:
score = base x q x exp(-t/t_ref) x exp(-charge/dose_ref) minus penalties for stage touches and extra attempts.
Limits: 20 requests/s, 2 sessions per operator, team of up to 4.

```
uv run python -m mickit.vsem                   # server info; with $env:VSEM_KEY set, also your challenges
```

## 2025 problem types (from the DTMicroscope notebooks)

AFM: imperfect probe, PID tuning, sparse scanning, deep kernel learning for structure-property.
STEM: EELS clustering, active learning with DKL, structure-property, blob image correction, atom finding.
Static data: hysteresis loop fitting, SHO fitting, cathodoluminescence.
