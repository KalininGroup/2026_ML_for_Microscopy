# Studies

Synthetic cases with known answers, used to choose the rules of the program before applying them to the real data. The criterion of each case was written before its run. The outcome of each one is in Section 4 of the [technical report](../docs/technical_report.pdf).

| Script | Question | Outcome |
|---|---|---|
| `case_planner.py` | does a greedy plan, by information per second, beat the simple baselines? | it won in 75% of the seeds, with 80% required; the heuristic plan was kept |
| `case_eds_dwell.py` | does a sequential test save EDS time with the same error? | 46% of the fixed time, with 70% allowed; adopted |
| `case_integration.py` | does another integration of the slopes improve the border? | gain at the border in at most 5% of the seeds; the Fourier method was kept |
| `case_relief.py` | which threshold marks notable relief? | no rule met the criterion; two readings are published, with their limits |
| `case_anomalies.py` | which rule finds anomalies with few false regions? | one rule passed here and then failed on the real data; no anomaly is published |
| `case_classes.py`, `case_classes_n90.py` | how many classes does a field hold? | no rule met the criterion in full; the Ashman separation was adopted, with its limits |
| `case_interlaced.py` | does the interlaced raster hold in synthetic worlds and on the other samples? | it needs neighbouring AFM lines to be alike |
| `probe_rigor.py`, `probe_affine_registration.py` | reference implementations of the registration | used by the tests to check the program |

`outputs/` holds the recorded output of each case. The slow tests run six of them again and compare the result, line by line.

Run a case from the root of the repository:

```bash
python -m studies.case_planner
python -m studies.case_relief Datasets/Brass/data/Brass
python -m studies.case_classes Datasets
```

`case_relief` and `case_eds_dwell` read the brass folder; `case_classes` and `case_interlaced` read `Datasets`; the others use synthetic data only. All random draws use fixed seeds.
