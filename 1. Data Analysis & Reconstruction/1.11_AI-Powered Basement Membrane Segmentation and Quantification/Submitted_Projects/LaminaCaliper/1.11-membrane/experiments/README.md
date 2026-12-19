# Experiments

One script per finding in `docs/REPORT.md`, in the order the findings build on each other.

| # | script | question |
|---|---|---|
| 1 | `operator_study_v1.py` | how much does the number depend on who places the line? |
| 2 | `brush_check_v1.py` | how wide is the expert's brush, compared with the membrane? |
| 3 | `traced_length_v1.py` | how much membrane must be traced for a stable number? |
| 4 | `third_line_v1.py` | is there a third dark line between the two? |
| 5 | `detector_p3d.py` | training of the detector |
| 6 | `nm_check_v1.py` | does the detected line give the same nanometres as the expert's? |
| 7 | `hybrid_v1.py` | does combining network and ridge filter help? |
| 8 | `means_and_modes_v1.py` | which average, and are there two populations? |
| 9 | `measure5_v1.py` | checks on the measurement rule |

Run from the repository root, with the dataset set up:

    LAMINA_DATA=/path/to/data PYTHONPATH=app:src:experiments:archive python experiments/<script>.py

The scripts are kept as they were run. Some need intermediate files that are not
shipped, so re-running every one of them from a fresh clone is not guaranteed.
