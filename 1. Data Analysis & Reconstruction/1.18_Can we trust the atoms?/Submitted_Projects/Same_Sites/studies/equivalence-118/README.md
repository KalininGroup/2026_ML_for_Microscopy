# Cutoff equivalence on two repeated-scan series

17 December 2026 · Rohitdutt Pujari · challenge 1.18 · [Protocol](PROTOCOL.md), hashed before any detection · [Rule study](../rule-118/README.md)

The rule study showed that filtering an image first and running the starter finder at 0.25 gives the detections the starter's own smoothing pipeline gives at another cutoff, computed from the image. This check repeats that on two experimental series the control had not seen. It needs no labels.

## Result

**The equivalence holds on every frame of both series.** The protocol asked for 99% of usable frames. This is the expected outcome. The starter does not clip the scaled image, and scaling commutes with a Gaussian filter, so the two pipelines threshold the same filtered image at two levels that can be converted into each other. The check confirms that the code behaves that way on new data. The finding is where the equivalent cutoff lands.

| Series | Frames | Identical at the equivalent cutoff | Largest coordinate difference | Equivalent cutoff, median (5th to 95th) |
|---|---:|---:|---:|---:|
| Zhang et al., SrTiO₃ | 500 | 500 | 3.4 × 10⁻¹³ px | 0.283 (0.277 to 0.287) |
| Vasudevan and Duscher, SrTiO₃ | 25 | 25 | 4.0 × 10⁻¹³ px | 0.299 (0.297 to 0.300) |

No frame fell outside the 0 to 1 range the finder accepts.

**On both series the equivalent cutoff is above 0.25.** That is the direction found on the Wei images (0.298) and the opposite of the ten experimental frames (0.222) and the synthetic set (0.201). Here the starter as shipped is the more permissive of the two orders: it returns 207,338 sites over the Zhang frames against 203,480 when filtering first, and 20,745 against 20,486 on the Vasudevan stack. In no frame does filtering first return more sites.

So of the four experimental data sets examined, the equivalent cutoff lies below 0.25 on one, the ten frames, and above it on three. The coverage lost on the ten frames comes from where the cutoff lands on those images. It should not be read as a general property of smoothing.

The direction depends on the cutoff as well as the image. The equivalent cutoff is a straight-line function of the cutoff asked for. In the [stress test](../repeat-118/stress/README.md), at 0.55 on the Zhang series, 830 spacings returned on filtering first, so there filtering first was the more permissive order. This check ran at 0.25 only.

## Limits

- Frames of one series are repeated scans of one field of view. This adds two specimens, both bulk SrTiO₃, not 525 independent images.
- The Zhang frames are interpolated to 15.625 pm per pixel before the finder sees them, as in [repeat-118](../repeat-118/README.md).
- Both series were used before in repeat-118, where the starter ran on some frames at 0.25 and 0.55. The equivalent cutoff had not been computed on them.
- Site counts are detections, not columns. Nothing here says which cutoff is right or how many of the extra sites are real. The [stress test](../repeat-118/stress/README.md) addresses that on the same series at another cutoff.

## Reproduce

Offline, NumPy only, no data:

```
python -E -B verify.py
```

It checks the lock and the output hash and rebuilds the summary from the 525 per-frame rows in `results.json`.

To run the detections again, set `ZHANG118` and `VASUDEVAN118` to the data folders described in [repeat-118](../repeat-118/README.md) and run `python -E -B check.py run`. That overwrites `results.json`.
