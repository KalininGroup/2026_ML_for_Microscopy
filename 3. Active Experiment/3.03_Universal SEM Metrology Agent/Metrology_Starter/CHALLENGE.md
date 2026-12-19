# Automated Metrology with a Virtual SEM

Build one program that controls a virtual scanning electron microscope (SEM) and takes **16 measurements on four types of samples**. Use any method you like.

Each task tells you what to measure. The microscope starts misaligned and out of focus, with the sample tilted and off centre. Adjust the microscope, find the feature and return one number.

**Practice** · Use [01_Practice.ipynb](01_Practice.ipynb) to try different samples and starting positions. The sandbox gives no grades.

**Scoring** · Use [02_Challenge.ipynb](02_Challenge.ipynb) when ready. Each operator gets **one answer per task** and no restart. You have 600 simulated seconds and 180 actions, including submission.

Send lengths in metres (`2e-6` for 2 µm) and ratios as decimals (`0.45` for 45%). Your team keeps its best score on each task, up to 16,000 points.

<details>
<summary>All 16 measurements and allowed errors</summary>

| Scored task | What to measure | Max error |
|---|---|---:|
| `um-mems-width` | Width of one MEMS comb finger | 2% |
| `um-mems-gap` | Smaller gap beside a moving finger | 3% |
| `um-mems-pitch` | Centre-to-centre spacing of adjacent moving fingers | 1% |
| `um-tilt-height` | Height of a finger from base to top | 3% |
| `um-asic-pad` | Full side of a square bond pad, including covered metal | 1.5% |
| `um-asic-m1-width` | Track width on metal layer 1 (M1) | 4% |
| `um-asic-m2-width` | Track width on metal layer 2 (M2) | 4% |
| `um-asic-m3-width` | Track width on metal layer 3 (M3) | 2.5% |
| `um-asic-m4-width` | Track width on metal layer 4 (M4) | 2% |
| `um-lens-diameter` | Outer diameter of the metalens | 1% |
| `um-lens-period` | Row spacing in the test grid beside the lens | 1.5% |
| `um-lens-pillar-diameter` | Diameter at the top of one test pillar | 3% |
| `um-pic-grating-pitch` | Centre-to-centre spacing of adjacent grating teeth | 1% |
| `um-pic-grating-duty` | Raised tooth width divided by pitch | 3% |
| `um-pic-spiral-pitch` | Centre-to-centre spacing of neighbouring spiral turns | 2% |
| `um-pic-cladding` | Oxide wall height divided by waveguide height | 4% |

Answers outside the allowed error earn zero points. Accuracy, microscope time and stage contact alarms affect your score.

</details>
