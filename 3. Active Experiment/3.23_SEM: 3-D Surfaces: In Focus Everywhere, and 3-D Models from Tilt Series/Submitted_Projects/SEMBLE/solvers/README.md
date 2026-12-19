# Algorithms (solvers)

Every folder here is one algorithm that the web app can run: it shows up in the "Algorithm" list of the Connect to
GeminiSEM screen and in the bench, with its parameters as editable fields. Nothing outside this folder can be run
from the app.

## Add yours

1. Make a folder `solvers/<your_name>/` (lower case, digits and `_`), for example `solvers/s2_adaptive_liza/`.
2. Put a `solver.py` in it that exports `SOLVER`:

   ```python
   class MyS2:
       name = "s2_adaptive_liza"
       tasks = ("S2",)                      # "S2" or "S3"
       params = {"n_scout": 9, "use_bsd": True}   # defaults; they become the fields in the app

       def solve(self, ep, params):
           s = ep.session                   # the challenge session: use s.twin and the mlm3.sem helpers only
           ep.progress("scouting", planned_frames=40)   # optional: shown in the app, and lets Cancel stop you
           ...
           return {"image": image, "focus_wd_mm": wd, "height_um": height}     # S2
           # S3: write a PLY/OBJ/STL (um, region frame) and return {"model_path": str(path)}

   SOLVER = MyS2()
   ```

3. Add a `README.md`: its first paragraph is the description shown in the app.
4. Open a pull request. After the merge and a deploy it can be selected.

## Rules a solver must keep

- Take frames only through `ep.session` (`session.twin` and the `mlm3.sem` helpers). Do not open your own session or
  start your own twin: the app gives you the microscope.
- No truth calls (`TwinTruth`, `TwinLastTruth`, `last_truth`, ...). They are refused during `solve`.
- S2: the last grabbed frame must be the task field at the task magnification, and the aperture must stay at 20 um
  or larger. A smaller one is refused.
- Write scratch files to `ep.workdir`, not into the repository.
- The same `solve` body is what `solution.py` will call for the hand-in, so keep it free of anything that only
  works on practice seeds.
