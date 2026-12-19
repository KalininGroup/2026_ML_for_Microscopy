# Sample, instrument or beam?
## What changed between five electron microscope frames, and why?

MicHackathon 3 · Challenge 1.10 · Team MicroSapiens · https://github.com/Jesus-OP/tem-sample-instrument-beam

Jesús Ortiz Perona · Jorge Reig Calatayud · Carmen Vidal Amorós · Luis Álvarez Mira
Miguel Baeza Sánchez · José Francisco Cánovas Cerezo

![](../figures/series_still.png)

---

## The problem: one symptom, three causes

* **Given:** five frames taken 2 s apart, the stage log, the voltage and the electron dose
* **Sample:** nothing changed except the logged stage moves
* **Instrument:** focus or astigmatism step, unlogged drift, or a detector defect
* **Beam:** the electrons damaged the specimen
* An automatic microscope needs the answer before it trusts its images
* 30 labelled cases, 60 hidden; graphene and apoferritin count twice in the score

---

## Metadata already identify the beam cases

* Specimen, voltage and dose find 10 of 10 labelled beam cases: no false alarm, no pixel read
* The images are needed for the harder question: sample or instrument?

![](../figures/metadata_beam.png)

---

## Method: decide like a microscopist

* Limits are 99% quantiles of 7,000 series simulated with TEM-view; every answer carries its reason

![](../figures/decision_moves.png)

---

## Result: 89.0 against 51.2 for the public baseline

* Sample vs instrument, where the images decide: 16 of 20
* The dose rule was added after seeing errors on these 30 cases; without it, 69.6

![](../figures/scoreboard_video.png)

---

## A Claude agent with the same measurements

* 86.9 vs 89.0 for the rules: indistinguishable on 30 cases, but every case is explained in words
* Simulated experiments help in this case, not on average

![](../figures/agent_trace.png)

---

## Where it fails: crystals, and few cases

* Graphene: a detector defect stands out. SrTiO3: unchanged samples overlap with instrument changes
* The rules call 3 of 6 labelled crystal samples "instrument"; we expect less than 89 on the hidden test

![](../figures/chi2_per_step.png)

---

## Take-home

* In this benchmark, metadata identify the beam cases; physics tests on the images decide sample or instrument
* Code, agent traces and pre-registration are public; developed with Claude Code, directed by the team
* https://github.com/Jesus-OP/tem-sample-instrument-beam

![](../figures/qr_repo.png)
