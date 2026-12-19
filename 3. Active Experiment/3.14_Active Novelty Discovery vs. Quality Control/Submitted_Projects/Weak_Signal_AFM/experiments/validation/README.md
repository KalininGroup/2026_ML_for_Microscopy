# Which possible discoveries need a second look?

**Claude can help prioritize a second look at conductive AFM readings. Its advantage over a simple numerical rule remains uncertain.** In 48 new simulations on each of two recordings, Claude flagged 14 of 18 and 9 of 11 injected faults among the readings our rules called possible discoveries. It also flagged seven and three candidates without an injected fault. A simple rule found most of the same faults. We would leave automatic removal off, especially for the three piezoresponse recordings.

![Rates of flags among readings with and without injected faults for each recording](validation.svg)

[High-resolution figure for all five recordings](validation.png)

## What did we test?

A weak current might be a real feature, a one-time error or a failing tip. Here we held tip sensitivity steady apart from jitter and tested **one-time errors that survived the existing checks**. The original fixed controller still chooses the sites and when to repeat. Claude Sonnet 5.5 sees the full sequence after acquisition at the same curve precision, with the labels, roles and injected faults hidden. It cannot direct the scan. Only its disagreements with retained discovery labels enter the review queue. We temporarily withheld those curves from a second map to measure the cost. No extra microscope calls were made.

The [earlier holdout](../review/README.md) had just five injected candidates from three scans. All five were flagged. We locked the new [simulation plan](protocol.md), [external transfer plan](raeder/protocol.md) and per-scan inputs before obtaining their respective judgments. The earlier scans are excluded. Of 168 fresh scans, 100 had candidates and got one review each. All 68 with no candidates count unchanged. The two methods share each trajectory down to the last measured value.

## Who gets flagged?

The first pair of fractions describes **candidate readings**, including confirming neighbors. A single discovery can have several readings. “Unmodified” means no transient was added. Native artifacts and genuine discoveries have no human labels here.

| Recording | Scans reviewed / all | Injected candidates flagged | Unmodified candidates flagged | Flags with an injection | Scans contributing injected candidates |
|---|---:|---:|---:|---:|---:|
| Original cAFM | 37/48 | 14/18 | 7/191 | 14/21 | 15 |
| Ræder cAFM | 20/48 | 9/11 | 3/64 | 9/12 | 9 |
| PTO 1.3 µm | 22/24 | 5/9 | 19/106 | 5/24 | 6 |
| PTO 1.7 µm | 8/24 | 1/1 | 6/28 | 1/7 | 1 |
| PTO 3 µm | 13/24 | 3/5 | 10/72 | 3/13 | 5 |

With 20,000 bootstrap draws of whole scans, the 95% intervals for the fraction of injected candidates flagged were **57–95%** and **50–100%** for the two cAFM recordings. For their unmodified candidates the intervals were 0.6–7.7% and 0–11.2%. These are conditional on each recording. The 1.7 µm PTO result rests on one injected candidate. Every draw containing it yields 1/1 and 7,233 draws have none. That interval carries no information about generalization.

Restricting the count to readings that **initiated** a discovery call gives a smaller picture.

| Recording | Injected initiators flagged | Unmodified initiators flagged |
|---|---:|---:|
| Original cAFM | 3/4 | 1/72 |
| Ræder cAFM | 4/5 | 0/24 |
| PTO 1.3 µm | 0/3 | 5/40 |
| PTO 1.7 µm | No injected initiators | 4/12 |
| PTO 3 µm | No injected initiators | 1/27 |

## What changes across the whole scan?

Of 8,380 readings, 253 were reference visits. We exclude these from fitting and detection totals. Each arrow runs from the fixed rules to the same rules plus temporary withholding. Both fits use the same Gaussian process. Error is RMSE divided by the spatial standard deviation of the true map. Always guessing that map's mean scores 1. Lower is better.

| Recording | Injected excluded | Unmodified excluded | Mean map error | Paired change, 95% interval | Better / tied / worse |
|---|---:|---:|---:|---:|---:|
| Original cAFM | 86 → 100 of 225 | 1 → 8 of 2,056 | 0.8686 → 0.8607 | −0.0215 to +0.0023 | 12 / 31 / 5 |
| Ræder cAFM | 112 → 121 of 230 | 18 → 21 of 2,016 | 0.9209 → 0.9174 | −0.0123 to +0.0057 | 8 / 38 / 2 |
| PTO 1.3 µm | 18 → 23 of 117 | 1 → 20 of 1,083 | 0.5289 → 0.5277 | −0.0049 to +0.0024 | 8 / 10 / 6 |
| PTO 1.7 µm | 64 → 65 of 111 | 47 → 53 of 1,089 | 0.6862 → 0.6848 | −0.00382 to +0.00003 | 4 / 19 / 1 |
| PTO 3 µm | 13 → 16 of 107 | 32 → 42 of 1,093 | 0.6527 → 0.6562 | +0.0004 to +0.0084 | 1 / 16 / 7 |

Both cAFM intervals include zero. The 3 µm PTO map got worse on average. All 168 pairs produced maps. A few cases explain why we keep the original curves.

- In the three scored regions of the original cAFM recording, the rules retained 229 of 229 unmodified measurements. Withholding flagged points left 224. In scan 81044 Claude flagged an entire unmodified group in the conducting region, including the initiating point and both neighbors.
- In Ræder scan 86011, two reference visits both received injected gain steps. The original guard stopped at call 30 despite a healthy tip. It quarantined 18 readings, 17 without injections. Both methods inherited this failure. We kept the scan.

## Could a simpler rule do the same job?

We matched the number of reviews within each scan. Uniform random selection would find **4.52** and **3.31** injected candidates on average, compared with **14** and **9** for Claude. On the three PTO recordings the random expectations were 1.74, 0.22 and 1.23 versus 5, 1 and 3 observed. The expected random count was specified in advance.

After seeing the totals we added [exploratory comparisons](baselines.md). Ranking cAFM candidates by their largest downward step found **13 and 7** faults at the same per-scan flag counts. Ranking the entire recording at the same total budget gave the same hit counts. Claude found all these faults. Its additional hits were three simulated leaks in only two scans, 81015 and 86044. The drop score is simple and cheap. A smooth ramp is challenging for it. These results motivate a direct test against a ramp score.

## Did the leakage result repeat?

**No.** In a [separate targeted test](challenge/README.md), Claude flagged a leakage candidate in **0/12** qualifying scans on the original grid and **1/12** on the external grid. Both numerical rankings matched those results at the same budget. Most scans received no flag at all. With zero faults injected, **4/24 scans on each recording** still received at least one flag. Rechecking each once would cost 5 and 6 additional readings per 1,200 calls respectively. We did not measure the outcome of a recheck.

This follow-up screened 512 additional trajectories to find the leakage cases and kept 48 separate controls. The 24 selected cases and 48 controls stay out of the main 168-scan estimates. We have evidence for a review queue on conductive AFM. We cannot justify an automatic filter or claim that language models are necessary for this task.

## What is independent?

Each randomized simulation has its own starts, visits and disturbances. The [MExpSimu data](https://pypi.org/project/mexpsimu/0.1.1/) supply one cAFM recording with two additional planted regions and three cyclic PTO recordings of one material. The [Ræder archive](https://doi.org/10.5281/zenodo.3349731) supplies a second, independently sourced 40 × 40 cAFM grid. We followed the [authors’ calibration](https://github.com/trygvrad/RNN-on-C-AFM-data/blob/1.0/prepare_data.py), used the forward branch and interpolated to 128 voltages. Its map uses position alone because there is no independent overview. No simulated region was added there.

The 10% transient probability and five equally likely fault types are stress conditions. On PTO we used cycle checks and provided cycle lengths and voltage steps to the reviewer. The disturbances are synthetic and have no PTO-specific calibration. The simulations reuse the same recorded signals. They do not measure performance on 168 independent specimens, on live instruments, at natural fault rates or under sustained tip degradation.

## Inspect and reproduce

- [Four MExpSimu recordings](summary.csv) · [Scans](scans.csv) · [Readings](readings.csv) · [Fault types](faults.csv) · [Baselines](baselines.csv) · [Ranked candidates](candidates.csv)
- [External cAFM](raeder/summary.csv) · [Scans](raeder/scans.csv) · [Readings](raeder/readings.csv) · [Fault types](raeder/faults.csv) · [Baselines](raeder/baselines.csv) · [Ranked candidates](raeder/candidates.csv)
- [Measurement checksums](inputs.json) · [External checksums](raeder/inputs.json) · [Prompts and collection](../validate_hybrid.py) · [Saved replies](replies/) · [External replies](raeder/replies/) · [Scoring](../validation_report.py)

From the project root on Python 3.12, install the pinned packages and verify the first four recordings from saved decisions.

```sh
python -m pip install -r scripts/requirements-summary.txt pytest
python experiments/validation_report.py --verify --workers 4
python experiments/validation_figure.py --verify
```

For the external checks, download the public archive once to a new file. The loader verifies its SHA-256 before parsing numeric data. If you already have it, set RAEDER_ZIP to its location and skip the download.

```sh
export RAEDER_ZIP=/tmp/raeder-3349731.zip
python experiments/raeder_cafm.py "$RAEDER_ZIP"
python experiments/validation_report.py --external --verify --workers 4
python experiments/validation_challenge.py --verify --workers 4
python experiments/challenge_report.py --verify --workers 4
python -m pytest -q tests/test_validation.py tests/test_validation_challenge.py
```

All verification uses saved judgments. Only explicit collection commands can contact a model. Model responses may vary in a new session. The verification checks exact inputs, decisions and output tables using the pinned numerical environment. The external archive stays outside the repository.

Amine Ait Elamiri with Codex. Claude Sonnet 5.5 supplied the blinded judgments.
