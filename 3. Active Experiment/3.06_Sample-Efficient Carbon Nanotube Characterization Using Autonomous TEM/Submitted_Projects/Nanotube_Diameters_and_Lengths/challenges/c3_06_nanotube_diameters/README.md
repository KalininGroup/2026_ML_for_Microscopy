# 3.6 Carbon nanotube diameters and lengths with little microscope time

> **In one sentence:** how soon can an automatic microscope know the diameters and lengths of the tubes in a sample? **Diameter:** off by 0.28 nm after 30 seconds (a plain histogram of the same tubes needs 120 s for that) and by 0.22 nm after 300 s, like the histogram. The head start at 30 s comes from the catalyst-to-diameter rule (diameter 0.85 times the catalyst particle), a recipe of the simulator that a real reactor would need calibrated; our method without this starting guess was not measured (the histogram, which uses none, is at 0.48 nm). **Length:** off by 19 % after 30 s and 15 % after 300 s, against 27 % from the reactor log without a microscope.
>
> **Where it fails:** for tubes longer than about 1.2 µm (13 samples of 25) the images add nothing to the log (19 % with or without them). For short tubes our method gains time only: after 300 s the plain histogram is as good (both 10 %). In one sample wrong readings ruin the diameters (1.17 nm).

| | |
|---|---|
| Status | Works in simulation. Lengths are measured only where tubes are shorter than about 1.2 µm; for longer ones the answer is in effect the reactor log's |
| Data | Simulated TEM of the organisers: 33 training samples, 25 evaluation samples from other syntheses |
| Checked by a microscopist of the team | Our starting assumption, tube diameter about 0.85 times the catalyst particle: in real growth a tube is indeed about as wide as its particle or a little thinner (an opinion, not a measurement). The exact factor comes from the simulator's recipes |
| Please check first | The factor 0.85 for a given reactor: it has to be measured there |

## The problem
Diameter sets the band gap of semiconducting nanotubes, and so the light they absorb. After each synthesis a grower needs the distribution of diameters and lengths, which today means measuring tubes one by one in a TEM. The challenge: choose where to look and at what magnification, and give good distributions as early as possible. The score is the *Wasserstein distance*: how far the estimated distribution is from the true one. Low is good.

## What we did
1. **Before any image** (`prior.py`): the reactor log gives the size of the catalyst particles. In the training samples the main diameter is 0.85 times that size.
2. **Look wide, then close** (`agent.py`): a wide view about 4 µm across finds the tubes; each is measured in a close view of about 2 s. Tubes thicker than 6.3 nm are read in the wide view.
3. **Read the images** (`net.py`): a neural network marks tubes and bundles and gives a diameter with its uncertainty. It was trained only on random specimens of ours.
4. **Combine** (`infer.py`): log and measurements are joined by Bayesian inference, which knows that thin tubes are often missed and bundles read badly.
5. **Lengths** (`lengths.py`), from the same wide views, no extra time: we follow the centre line of each marked tube from end to end. Tubes cut by the edge, or read as thinner than 2 nm (seen in pieces), are not used. Long tubes seldom fit in the view; the inference corrects for this and starts from growth time and feed in the log.

## Results
Mean error on the 25 evaluation samples, with the agent and the length method fixed beforehand. Diameters, in nm:

| | 30 s | 60 s | 120 s | 300 s |
|---|---|---|---|---|
| **Our method** | **0.283** | **0.265** | **0.219** | 0.219 |
| Histogram of the same tubes | 0.483 | 0.405 | 0.288 | 0.227 |
| Reactor log only, no microscope | 0.433 | 0.433 | 0.433 | 0.433 |

Lengths, in % of the median length of the sample. The limit of 1.2 µm was already used on the training samples:

| | 30 s | 60 s | 120 s | 300 s |
|---|---|---|---|---|
| **All 25, our method** | **19.4** | **16.5** | **16.4** | **14.9** |
| Histogram of the lengths read | 35.5 | 31.8 | 37.1 | 26.3 |
| Our method without the log | 35.4 | 28.8 | 29.0 | 15.2 |
| Reactor log only | 26.8 | 26.8 | 26.8 | 26.8 |
| Simple choice: log if it predicts over 1.2 µm, else histogram | 27.1 | 22.9 | 20.4 | 14.7 |
| **Short, under 1.2 µm (12), our method** | **18.7** | **13.0** | **12.1** | **10.1** |
| Histogram / log | 31.4 / 35.5 | 22.5 / 35.5 | 18.6 / 35.5 | 9.7 / 35.5 |
| **Long, over 1.2 µm (13), our method** | **20.0** | **19.7** | **20.4** | **19.4** |
| Histogram / log | 39.2 / 18.9 | 40.3 / 18.9 | 54.2 / 18.9 | 41.6 / 18.9 |

![Detections, failures and errors](result.png)
*Top: what is read, with the true value. S25 has the median length error, but it is an easier example than usual: its tubes are thick and the four readings shown are within 1 %. S2 has the largest length error, S18 the largest diameter error. Bottom: errors; the length curves are the mean of short and long samples, which behave differently (table).*

- **Diameter: the gain is time.** At 300 s there is no gain over the histogram on average, and in 8 samples of 25 the log alone was better than our answer.
- **Length: who makes the gain.** For short tubes, the images: log and images together are better than either alone up to 120 s, and at 300 s the histogram is enough. For long tubes, the log: without it our method has 42 % at 120 s and comes near the log only at 300 s (21 %). The simple choice, made after we saw these results, is as good as our method at 300 s; our lead over it is clear at 30 and 60 s (8 and 6 points) and not certain at 120 s.
- **The histogram had a fair chance.** It uses tubes read as thicker than 2 nm, and the log where none is read yet (4 samples at 30 s, 3 at 60 s). Six other limits from 0 to 4 nm give at best 33, 32, 28 and 27 %; corrected for cut tubes it has 23 % at 300 s (`results_lengths_rivals.txt`).
- **Single tubes.** On the training samples, 87 % of 656 whole tubes read as thicker than 2 nm were within 20 % of the true length. Thinner ones: 20 %.
- Ten wide views alone (30 s, no close views) give lengths at 16 %.

**Where it fails.** Sample S18: the log was right (0.03 nm), the images made it worse (1.17 nm at 300 s). The cause: six bundles of 8 to 34 thin tubes were read in the wide view as single tubes of 6 to 13 nm, and no close view checked them.

**An optional guard, off by default** (`GUARD=1`), accepts thick readings from the wide view only after three close views agree. **No number in the tables or the figure uses it.** We made it after S18 had failed, so S18 is not a fair test of it. On evaluation samples S1 to S20 (the last five were not run) it takes S18 at 300 s from 1.32 to 0.08 nm. Without S18 the mean goes from 0.164 to 0.149 nm at 300 s, but from 0.232 to 0.281 at 30 s: it costs time at the start, and the challenge asks for a good answer early. So it stays off.

## Why we believe it
- The evaluation samples come from other syntheses. The settings of the length method were fixed on the training samples before the evaluation ones were run.
- The network never saw the organisers' specimens.
- A second run of the 25 samples on another computer gave diameter errors of 0.289, 0.264, 0.213 and 0.224 nm: the means agree, single samples moved by up to 0.14 nm. S18 failed again (1.32).
- Thin tubes lost and thick ones noticed more easily are known from real TEM work (Castan et al. 2020).

## Limits and open doubts
- **The knowledge comes from the simulator's recipes**: the 0.85 law, the statistics of bundles, the growth law of the length, and one length distribution for thin and thick tubes of a sample. A tube about as wide as its catalyst particle is also what a microscopist of the team expects in real growth, but the factor needs its own calibration in a real reactor.
- **Long and thin tubes.** 59 % of the marked tubes over 2 nm were cut by the edge. The correction removes most of the lean to short lengths (training samples over 1.2 µm: from -12 % to -4 %) but does not lower the mean error (13 % with or without it, all training samples). A lower magnification was not tried.
- **Crossing tubes** can be joined or cut short. In the view of a crowded sample (S9) we looked at, almost all tubes merge into one object that cannot be used.
- **The histograms are our own baselines**: they use our network and our choice of tubes. The organisers give no reference agent and no score for lengths.
- **Beam damage is not considered.** In reality thin tubes are destroyed first.
- The organisers' encrypted test set was not used.

## How to run it
From the repository root: `bash challenges/c3_06_nanotube_diameters/scripts/NAME.sh`

1. `gen.sh`: simulator and samples at fixed versions, environment, 13 GB of training images. `train.sh`: the two networks, on one GPU. The trained ones are in `weights/`: with them copied to `outputs/3.06/`, only the first lines of `gen.sh` (simulator, samples, environment) are needed.
2. `eval_b.sh`, `final.sh`: the diameter table (`results_compare.txt`, `results_eval.csv`).
3. `lengths.sh`: the length tables (`results_lengths.csv`, `results_lengths_rivals.txt`) and the figure, 2 to 4 minutes per sample. `guard.sh`: with and without the guard, on training samples.

The commands of `lengths.sh` were run for this page; training was not repeated.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- [Simulator](https://github.com/cab-ucf/tem_sim) and [samples](https://github.com/cab-ucf/tem_cnt_data), C. Brown's group, University of Central Florida (GPL-3.0).
- Biases of counting tubes in TEM: [Castan et al. 2020](https://arxiv.org/abs/2010.00835).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
