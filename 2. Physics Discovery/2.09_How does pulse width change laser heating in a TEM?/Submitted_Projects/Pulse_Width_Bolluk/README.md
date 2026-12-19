# How does pulse width change laser heating in a TEM?

**Microscopy Hackathon 3 · Problem 2.9 (Ben Wolf, Waviks, Inc.)**
Team UConn: Meltem Bolluk, Serzat Safaltin, Mehedi Hassan Dipu, Mason Freund

**Answer.** Yes, a 300 µs pulse at 9.2 mW is worth testing on MoSe₂. Our model says it heats the film 39 % less (35–42) than the published 10 ms pulse: 448 K instead of 543 K. In our cautious limit it still heats 27 % less.

![Heating and cooling curves](waviks-pulse-heating/outputs/rep_fig2_curves.png)

## Run it

```bash
cd waviks-pulse-heating
pip install -r requirements.txt
python hybrid.py                              # the submitted results, about 1 minute
python hybrid.py --power 12 --pulse-us 500    # any laser power (mW) and pulse width (µs)
```

Or open `waviks-pulse-heating/pulse_heating.ipynb` and choose Run All. No GPU, network or movie files are needed.

## What is here

| Folder or file | Content |
|---|---|
| [`waviks-pulse-heating/`](waviks-pulse-heating/README.md) | The submitted model, notebook, data and results |
| [`REPORT_2PAGE.pdf`](waviks-pulse-heating/REPORT_2PAGE.pdf) | Two-page report |
| [`REPORT_SUPPLEMENTARY.pdf`](waviks-pulse-heating/REPORT_SUPPLEMENTARY.pdf) | How the model works, checks and benchmarks |
| [`earlier_models/`](earlier_models/README.md) | Earlier development versions by the team |

Data: Liu, C., Lin, Y.-C. et al., *ACS Nano* 15, 8638 (2021), and the Waviks starter package. Movie frames are used under CC BY-NC 4.0 with attribution.
