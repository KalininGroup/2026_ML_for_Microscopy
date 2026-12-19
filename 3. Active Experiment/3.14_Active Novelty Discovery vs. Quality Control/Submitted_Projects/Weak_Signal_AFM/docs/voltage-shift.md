# What if current starts rising later?

In [Jiang et al. (2019), Figure 2](https://www.mdpi.com/1996-1944/12/3/459), one probe abruptly needed a higher bias to reach 10 pA. That observation prompted a second test. A fixed reduction in sensitivity scales a whole curve vertically. A shift in bias moves features horizontally and can affect sites by different amounts.

In the [interactive replay](../demo/index.html), open **Results** and select **Shift the voltage**. Change the offset to see the same site before and after the transformation.

## A different fault, the same controller

For every affected call we return the site's recorded current at the applied voltage minus a fixed offset. We interpolate linearly and use the first measured current below the recorded range. We add independent lognormal gain noise (log standard deviation 0.05) to each curve and Gaussian noise (standard deviation 0.3 pA) to each point. Neither the recorded overview nor the target for scoring changes.

Our data span 0–1.25 V. The paper used a different sample and a much wider voltage range. We chose the shifts and noise levels ourselves to test sensitivity within this recording. This simulation cannot establish a physical cause, reproduce the paper's probe degradation or calibrate a real instrument.

| Offset | Warned | Stopped | Median delay to warning | Shifted readings kept per scan | Map error |
|---|---:|---:|---:|---:|---:|
| 0 mV | 0 | 0 | — | 0 | 0.753 |
| 50 mV | 45 | 0 | 13 | 24.14 | 0.770 |
| 100 mV | 100 | 0 | 7 | 22.51 | 0.824 |
| 200 mV | 100 | 91 | 5 | 2.58 | 0.951 |
| 300 mV | 100 | 100 | 4.5 | 0 | 0.943 |

Each row represents 100 scans. Every stop also counts as a warning. Delay counts calls after the first shifted reading, among warnings only. There were no pre-onset warnings. Both final columns are averages across the full row. Map error is RMSE divided by spatial standard deviation.

At 50 mV most scans missed the change. At 100 mV all scans warned, yet the fit retained 22.51 affected readings on average. At 200 mV nine stopped scans still kept affected data. A warning can move the boundary for discarding readings. [Changing that boundary](rollback.md) has costs.

## Reproduce

Use the [summary dependencies](../scripts/requirements-summary.txt) and run from the repository root.

```sh
python scripts/voltage_shift.py
python scripts/build_demo.py
```

The [500 scans](../results/voltage-shift.csv) use the unmodified cAFM recording, spread sampling and the standard adaptive guard. Seeds 44000–44099 share the same noise draws, starting sites and switch time across offsets. The switch occurs uniformly between readings 11 and 36. The controller has at most 50 readings, including reference checks. The code verifies equality of every measured site and scalar value before the offset. No transient artifacts are injected.
