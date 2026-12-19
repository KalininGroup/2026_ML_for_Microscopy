# q1: learned settings predictor for the tuning tool (simulation only)

**What it is.** A small network (`copilot/quality/tune_net.py`, an ensemble of 5 MLPs, 53 features) reads ONE scan taken at the
user's current settings, together with those settings and the scanner's resonance. It proposes rate, Ki, Kp and setpoint
directly. It was trained on 10,291 simulated cases. In each case the existing tuning search (`tune_settings.optimise`, not
changed) had found settings that keep the first scan's error; the network learned those settings.

**One-time test.** 150 cases drawn at 10:37, before any result, with the pass rule written into `test_cases.json`. 8 were
skipped because the start scan already lost contact, leaving 142. Each chosen setting was graded on 3 new scans against the TRUE
error of the start settings. "Times faster" means time per line at the case's OWN start settings divided by the time per line
chosen. It is not track Q's 1.4-2.8, which is measured against a different reference.

| | times faster (median) | error / start (median) | error above 1.05 | contact lost | scans |
|---|---|---|---|---|---|
| search (today's tool) | 2.14 | 0.97 | 8 % | 0 of 142 | 33 |
| network alone | 2.08 | 0.97 | 6 % | 2 of 142 | 1 |
| network + 6-scan search | 1.98 | 0.96 | 5 % | 1 of 142 | 7 |

By sample: silicon 1.40 / 1.32, microstructure 2.57 / 2.58, spikes 2.88 / 2.80 (search / network alone).

**Pass rule: not passed, on one criterion.** Both variants meet the speed and scan-count parts. Both fail "lost contact not above
the search's", because the search lost contact in none of the 142 cases. The network alone lost contact in 2 cases, the network
plus short search in 1. All were spikes with a low proposed setpoint (1.1 nm and 2.6 nm).

**What works.** The network reproduces the search's choice of rate and Ki on held-back cases: mean error 0.09 and 0.13 in log2,
against 0.74 and 0.97 for a constant answer. From one scan it reaches nearly the same speed-up as the 33-scan search, at the
same true error.

**What it gives the user (simulation).** A settings proposal after one scan instead of about 33. The scan time saved is about the
same as with the full search. Because of the 2 lost-contact cases on spikes, it is not yet safe as a replacement. It fits as a
starting point for the existing search, or as a proposal that the existing quality check confirms with one scan. The setpoint
output learned nothing (0.17 against 0.17 for a constant answer) and should be kept at the user's value. Not tested on hardware.

Files: `scratches/q1_tune_net.py` (data, training, test), `results/q1_tune_net/test_result.txt` and `.json`, weights outside
the repo in `copilot_data/q1_tune_net/tune_net.pt` (plain tensors, loaded with `weights_only=True`).
