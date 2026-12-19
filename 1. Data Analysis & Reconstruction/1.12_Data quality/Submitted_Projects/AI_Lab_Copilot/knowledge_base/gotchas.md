# Gotchas

Updated: 2026-12-15

Each entry carries a status `ANTICIPATED`, `OPEN`, or `RESOLVED (YYYY-MM-DD)`
plus symptoms, evidence, fix, and residual risk.

## ANTICIPATED: private repo vs open-submission rule
- Symptom: hackathon FAQ says all submitted data, code, results must be open; shared repo is private.
- Evidence: [research summary](sources/2026-12-11-research-prior-hackathons.md) (Not verified by us).
- Fix: separate public submission repo generated from an allowlist, never linked to this one:
  [ADR-0001](decisions/0001-public-repo-generated-from-allowlist.md), [git-publish](workflows/git-publish.md).
- Residual risk: prior STM-simulation / ML-DFT work; decide before ingesting it.

## ANTICIPATED: `nanosurf` 2.x may not support Naio
- Symptom: 2.0.7 docs do not name Naio; 1.9 docs do.
- Evidence: [Nanosurf Python tooling](sources/2026-12-11-research-nanosurf-python.md).
- Fix: test on the instrument PC; fall back to `nanosurf<2`. Scripting Interface option must be active.
- Residual risk: scripting option may need a licence.

## RESOLVED (2026-12-14): DTMicroscope server does not start on Windows via entry point
- Symptom: `run_server_afm` / `run_server_stem` shell out to `nohup python ... &`, which doesn't exist on Windows.
- Evidence: `DTMicroscope/commands.py` at `17245ba`.
- Fix: run `python scripts/dt_server.py` (also speeds up `real_PID` about 40x); pass an absolute `data_path`.
  See [digital twins 2026](concepts/digital-twins-2026.md).
- Residual risk: only one artefact per `modification` list takes effect (returns inside loop).

## OPEN: `microhack` python crashes in numpy when the env is not activated
- Symptom: running `<conda root>\envs\microhack\python.exe` directly makes any BLAS call crash with
  Windows error `0xc06d007f` (for example `a @ a`, or matplotlib's `fig.canvas.draw()`). Imports still work.
- Evidence: PC 1, 2026-12-14. Same code passes under `conda run -n microhack`. `PATH` lists
  `F:\Mamba\Library\bin` first, so the Mamba base's MKL/OpenMP DLLs load instead of the env's (inferred).
- Fix: always run from an activated env (`conda activate microhack` or `conda run -n microhack ...`),
  including the DTMicroscope server and the Jupyter kernel.
- PC 2, 2026-12-14: reproduced. `<conda root>\envs\microhack\python.exe` run directly dies at the
  first `a @ a` (imports pass, exit 127 from Git Bash); the same script passes under `conda run -n microhack`.
  So this is not specific to PC 1's Mamba PATH.
- Also PC 2: `conda run -n microhack python -c "<multi-line code>"` fails with a conda error report. Pass a
  script file instead.
- PC Tim, 2026-12-15: in a process pool the symptom is `BrokenProcessPool` (workers die in `polyfit`), seen in
  `copilot/official/scoring.py` at `601e6ce`. Cause confirmed by track A as the DLL search order. Code-side fix
  in `5f8b61d`: before importing numpy, put the env's `Library\bin` first on `PATH` and call
  `os.add_dll_directory` on it; workers inherit it. Rerun by the supervisor session with the bare interpreter
  path: "all checks passed". Covers only modules that import `copilot.official.scoring`; everything else still
  needs `conda run`. Proposed, not decided: move the two lines into `copilot/__init__.py` after the `m0` merge.
- PC Tim, 2026-12-15 evening (track A, after the env update to PyTorch 2.15.0 CUDA): `scratches/torch_check.py`
  passes under `conda run -n microhack` and exits 127 with the bare interpreter ("Cannot load symbol
  cudnnGetVersion"). PyTorch jobs need the activated env; the DLL fix in `copilot/official/scoring.py` does not
  cover them (Not verified whether it would if imported first).
- Residual risk: cause on PC 2 not diagnosed (which DLL is missing is Not verified).
- Also hits the Auburn 3.10 emulator (2026-12-14): `numpy.polyfit` in its baseline kills a direct `python.exe` run;
  its tests pass under `conda run -n microhack`.

## OPEN: PyTorch pip wheel collides with the env's OpenMP runtime
- Symptom (PC 2, 2026-12-15): after `pip install torch==2.14.1+cu126` (PyTorch's own wheel index) into `microhack`,
  any script that imports torch and then makes a numpy BLAS call dies with
  `OMP: Error #15: Initializing libomp.dll, but found libiomp5md.dll already initialized.` Both import orders fail.
- Cause (from the message and `conda list`): the env's numpy uses conda-forge MKL with `llvm-openmp` (`libomp.dll`);
  the pip wheel bundles Intel's `libiomp5md.dll`. Two OpenMP runtimes in one process.
- State: the wheel and its three dependencies (`sympy`, `mpmath`, `networkx`) were uninstalled again; the env is back
  to the `environment.yml` state and both self-checks (`scripts/dt_feedback.py`, `scripts/auburn_fast.py`) pass.
  `environment.yml` was not changed. Scripts that did not import torch kept working while it was installed.
- Do not use `KMP_DUPLICATE_LIB_OK=TRUE`: it can give silently wrong results, and the Auburn scans must stay
  bit-identical.
- Candidate fix, Not verified: the conda-forge CUDA build (`pytorch=*=cuda*`), which shares the env's OpenMP, with
  `numpy=2.5.5` and `scipy=1.18.1` pinned. Its dry-run solve took more than 10 minutes on PC 2.
- Dry run (PC 2, 2026-12-15): clean. It adds 7 packages (`pytorch` and `libtorch` 2.15.0 build `cuda134_mkl`,
  `libcudnn`, `cuda-*` 13.4; 2.2 GB download) and changes no installed package. `cuda-arch 7.5` in the plan means
  compute capability 7.5 or higher is needed (RTX 3080 is 8.6; check PC 1's GPU).
- The real install was started and then stopped by the host because the PC ran low on RAM (6.7 of 31.7 GB free
  afterwards). Nothing was installed: `conda list` shows no torch package, `scripts/dt_feedback.py` self-check passes.
  Command to rerun: `conda install -n microhack -c conda-forge -y "pytorch=*=cuda*" "numpy=2.5.5" "scipy=1.18.1"`.
  Whether this build really avoids the OpenMP error is still Not verified.
- Later on 2026-12-15 the user ran that command in their own terminal on PC 2 (user's statement; result not seen in
  the session). Before relying on it: check `conda list -n microhack` for `pytorch`, then run a script that imports
  numpy, numba and torch, does a numpy matrix product, a numba `prange` loop and a GPU operation twice (outputs must
  be bit-identical), and rerun both self-checks. Only then add `pytorch` to `environment.yml` and install on PC 1.

## ANTICIPATED: blind-test detector must not import Auburn simulator or metrics
Evidence: prior-work scout read the Auburn README, 2026-12-15 ([hackathon and Auburn](concepts/prior-work-hackathon-auburn.md)).
The blind-test branch ships no `simulator.*`, `evaluation/metrics.py` or `score.py`. Fix: copy any kernel or
tip-catalog code the detector needs into our package; test the detector import in a tree without those modules.

## ANTICIPATED: MCP Python SDK 2.x moved FastMCP
Evidence: scout, 2026-12-15 ([LLM agents](concepts/prior-work-llm-agents.md)). PyPI `mcp` 2.3.0;
`from mcp.server.fastmcp import FastMCP` fails, new class `mcp.server.mcpserver.MCPServer`. All examples use v1.
Fix: pin `mcp[cli]<2` or use the new import. Neither `mcp` nor `anthropic` is in `microhack`.

## ANTICIPATED: scikit-image not in `microhack`
Evidence: scout checked with find_spec, 2026-12-15. scipy is present; PyWavelets and torch are not on PC 1.
Fix: use scipy/numpy versions (MAD sigma in a few lines) or add scikit-image to `environment.yml`.
