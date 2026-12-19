# On-the-fly analysis of WaveMode scans

This folder analyses a WaveMode nanomechanical scan **while it is being measured**. After every few scan lines it reports:

- how many materials the sample contains, and where they are
- whether there is a fibre network
- whether the answer has settled, so the scan could stop or move on
- where to take force spectroscopy next

It answers challenge 1.13 ("segment the data into regions and estimate how many different materials appear in the sample").

| Start here | What it is |
|---|---|
| [on_the_fly_analysis.ipynb](on_the_fly_analysis.ipynb) | Replays a saved scan line by line and analyses it live. Outputs are saved, so you can read it without running it |
| [methods_summary.pdf](methods_summary.pdf) | Two pages: every method, its idea, its performance |
| [method_comparison.ipynb](method_comparison.ipynb) | The full comparison: 11 phase methods, 4 fibre methods, 2 pipelines |

## Run it

```
pip install -r requirements.txt
jupyter lab on_the_fly_analysis.ipynb
```

The notebook looks for `2026-12-16_22-55-11_Mode_Probe_Sample.nhf` beside itself, in a `data` folder one or two levels up, and in Downloads. The link to the file is in the repo's `data/README.md`.

In your own script:

```python
import live
run = live.replay("my_scan.nhf", use=["Quick", "Joint"], on_update=lambda l, u: print(u["text"]))
run.spectroscopy_points()                                # positions in µm
```

## How it works

```
one scan line of force curves
   │  wavemode.py     force = k · (sensitivity · deflection − free wave), then ~12 numbers per curve
   ▼
property maps so far (adhesion, stiffness, dissipation, contact time, ...)
   │  every 25 lines, from 20% of the scan on
   ▼
Quick or Joint        pipelines.py  (or any of the 15 single methods in methods.py)
   │
   ▼
materials · areas · fibres · certainty  →  agreement of forward and backward scan  →  settled?
```

**1. Measure the line.** Each force curve is reduced to a few numbers as soon as its line arrives. The raw curves are then no longer needed. This takes about 50 ms per line and direction. The microscope needs 300 ms on the new scan.

**2. Remove drift.** Pixels are split in two with k-means. Line offsets and a slow background are measured on the matrix only, then subtracted. Domains therefore do not distort the correction.

**3. Count the materials.** The code tries 4, 3 and 2 groups. Two groups count as different materials only if the histogram between them dips below 45% of the lower peak. If nothing dips, the answer is one material. A material also has to be found in both scan directions.

**4. Assign every pixel** to the nearest group centre, measured relative to the spread of the data.

**5. Find fibres.**
- **Quick** does this after step 4, inside the matrix: it filters the slope map for one line spacing and direction at a time and converts the response to a probability.
- **Joint** adds a second line filter and lets matrix, domains and fibres compete for each pixel, with a bonus for neighbours that belong together.

A network is reported only if fibres cover at least 7% of the searched matrix and lie in the same places in both scan directions.

**6. Decide whether it has settled.** Four updates in a row must give the same number of materials, domain areas within 1 percentage point and fibre areas within 3.

## Which one to use

| | Quick | Joint |
|---|---|---|
| Use it for | during the scan | after the scan, or during it if time allows |
| Time per image and direction | about 2 s | about 3 s |
| Simulated images: materials counted correctly | 17 of 18 | 17 of 18 |
| Simulated images with 2 or 3 materials: accuracy (ARI, 1 = perfect) | 0.98 | 0.98 |
| Real scans: lowest agreement with the majority of methods (ARI) | 0.84 | 0.84 |
| Fibres: F1 on hand labels / simulated images | 0.68 / 0.52 | 0.69 / 0.57 |

The next best method had a lowest agreement of 0.60. `use=live.ALL` runs all 17 methods side by side for comparison. That takes 30 to 45 s per update on the new scan, so it is not for routine use.

## Results on the two kinds of sample

- **Polymer electrolyte blend (December 2026, 10 µm):** two materials. Domains cover 43% of the area; they are stiffer, stick less and let go earlier than the matrix. No fibre network. Settled after half of the scan.
- **PS-LDPE (seven scans, 95–106 °C):** two materials in all scans. A fibre network at 95.4 °C and 96.5 °C, none at 105–106 °C.

## At the microscope

**Frame by frame, works now.** `live.watch(folder)` waits for new `.nhf` files, for example in the gallery folder of Nanosurf Studio, and analyses each one once it is complete. This was tested by copying a file into an empty folder.

**Line by line, needs one connection.** `LiveScan.feed(row, direction, volts, topo)` is the only call an instrument script has to make. The script also needs a `Scan` object for the settings; an earlier file with the same settings will do. The documentation of Nanosurf's Python package (`nanosurf` 2.0.7) describes starting, pausing and stopping a scan, but we found no command that hands over raw WaveMode curves during the scan. **Nothing here has been run on an instrument yet.**

## Units: read this before using other tools on new files

Studio 18 stores the free wave in **volts**. Studio 16 stored it in **metres**. Code that assumes metres gives forces around 10⁸ nN and a meaningless segmentation on the new file. `wavemode.py` reads the unit from the file and converts it. `analysis/analyze_scan.py` handles both units too. `wavemode_lamella_package` does too since 17 December 2026, but it only accepts scans of 512 × 512 pixels with 612 samples per curve.

## Limits

- The true material map of a real scan is unknown. "Agreement with the majority" is not proof. Simulated images have a known answer but are simpler than real samples.
- The 45% dip and the 7% network rule were set on these eight scans and earlier simulated images. Check them on a new kind of sample.
- A slow change across the image can look like a material. One PS-LDPE scan shows a false third material in the forward direction; the backward direction corrects it.
- In the one simulated image that failed, fibres in a sample with one material were counted as a second material.
- The fibre search was calibrated on hand labels from PS-LDPE.
- Forces use the spring constant and sensitivity in the file, which look like nominal values. Use them as relative numbers.
- The maps show mechanical differences. They do not say which chemical a region is.
- The 11 + 4 methods were rewritten from their descriptions in `Segmentation_method_comparison.ipynb` so that they run on any scan. Small differences from the original are expected. The repo's `analysis/compare_methods.py`, added on the same day, also runs all 15 methods on any scan; the two versions have not been compared with each other. Methods 10 and C come from the `wavemode_lamella_package`, which shares an author with the two pipelines.

## Files

| File | Content |
|---|---|
| `wavemode.py` | reads `.nhf` files, force curves to property maps |
| `methods.py` | the 11 phase methods and 4 fibre methods |
| `pipelines.py` | Quick and Joint |
| `live.py` | `LiveScan`, `replay`, `watch` |
| `figures.py` | live display and figures |
| `phantom.py` | simulated images with a known answer |
| `benchmark.py` | repeats all tests except the timing: `python benchmark.py results scan1.nhf scan2.nhf ... --labels lamella_labels.json` |
| `fibre_calibration.json`, `fibre_segments.json` | fitted numbers for the fibre methods |
| `results/` | tables with all test results, and two example figures |

## Sample credits

Polymer electrolyte and zwitterion synthesized by Michelle Lehmann. Film prepared by Winnie Shi (CNMS, ORNL). Film of P(MTFSI)Na, poly(sodium (trifluoromethane)sulfonimide methacrylate), blended with the plastic-crystal zwitterion EOImTFSI at a 1:4 polymer monomer : zwitterion molar ratio; dissolved in methanol (0.167 M), drop cast on a silicon wafer at 68 °C, dried under vacuum at 120 °C overnight.
