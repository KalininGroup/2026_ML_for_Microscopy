# Challenge 3.19 audit — are we doing what the card asked?

Card: estimate eutectic-carbide area fraction, report uncertainty,
decide accept / request another observation / flag; registered
SE/BSE × low/high-dwell views; robust measurement and
acceptance/rejection first, then acquisition decisions by replay;
executable notebook + decision trace showing when extra observations
help and when they do not; compare error, coverage, wrong-stop rate
and cumulative cost against fixed acquisitions and random upgrades;
held-out specimens; training-average sanity baseline; dwell-based
cost proxy.

| Requirement | Verdict | Evidence in repo |
|---|---|---|
| Estimate eutectic-carbide area fraction | **Yes** | Classical 3-class Otsu → U-Net → µSAM → hybrid → synthetic → final mixed-synthetic hybrid, 15.67 → 4.58 pp MAE (README table; `results/`) |
| Report uncertainty | **Yes** | SE/BSE disagreement, entropy, ambiguous mass, seed probability std, branch disagreement, with Spearman vs error (README; summary JSONs; `results/FINAL_DECISION_TRACE.csv`) |
| Decide accept / request / flag | **Yes, with honest limit** | Replay starts BSE-low, requests SE-low, then accept/flag. Conservative classical rule: 1/12 accepted, 3.19 pp, 0 wrong stops. Final seed-std rule: 10/12, 4.83 pp, 0.40 wrong-stop — stopping is **not solved** and is stated as such |
| Registered low/high-dwell SE/BSE views | **Yes** | All 48 images / 12 regions / 3 specimens used in baselines and replay; headline estimator deliberately uses only the two cheap low-dwell views |
| Robust measurement + acceptance/rejection first | **Yes** | Classical estimator and LOSO-calibrated accept/flag policy precede AI stages in README and `code/classical/` |
| Acquisition decisions through replay of recorded views | **Yes** | `ACQUISITION_REPLAY.md`; `code/classical/know_when_to_stop.py` replay policies; decision traces |
| Executable notebook | **Yes** | `code/classical/3_19_know_when_to_stop.ipynb` plus a Colab notebook per AI stage in `code/*/` |
| Decision trace: extra observations help / do not help | **Yes** | `results/FINAL_DECISION_TRACE.csv` (12 regions, both rules, costs, wrong-stops) and `results/decision_trace_real_v2.csv`. SE-low request helped 9/12; high-dwell pair would help vs classical in 2/12; all-4 mean beats final in 0/12 |
| Compare error, coverage, wrong-stop, cumulative cost | **Yes** | `ACQUISITION_REPLAY.md` table; `results/results_real_v2.csv` |
| vs fixed acquisitions and random upgrades | **Yes** | Always-low 15.67 pp/0.42, always-high 14.48/10.91, always-all-4 13.03/21.81, random upgrades 15.05/5.66 (cost µs·Mpx) |
| Held-out specimens | **Yes** | Leave-one-specimen-out throughout; test specimen never in training; calibration fitted on other specimens only |
| Training-average sanity baseline | **Yes** | 14.26 pp MAE, coverage 12/12, wrong-stop 1.00, cost 0 |
| Dwell-based cost proxy, documented | **Yes** | Cost = dwell µs × megapixels; cheap pair 0.84 vs all-4 21.81 µs·Mpx; stated as proxy, not instrument time/dose |

## Remaining gaps / partials (stated openly, not hidden)

- **Calibrated stopping does not transfer safely across specimens.**
  This is a result, not an omission: ranking works, calibration
  fails, AsCast is systematically under-estimated (9.57 pp).
- The sequential policy never buys high-dwell views. That is
  evidence-based (they do not pay for their cost here), and the
  replay table/trace now show that evidence explicitly.
- Only 12 regions / 3 specimens; estimator selection during the
  hackathon carries selection bias (each AI endpoint predeclared).

