# KikuchiAlign

**From one Kikuchi or CBED pattern to the holder tilt (α, β) that brings the zone axis onto the beam.**

Made for Microscopy Hackathon 3. The program only calculates. It cannot move a microscope.

![One pattern in, two holder angles out](docs/align.png)

*A simulated pattern. The red ✕ is the zone axis, the blue + is the beam, and the answer is at the top right.*

## How it works

1. **Find the zone axis.** Every crystal plane leaves a band, or a pair of lines, in the pattern. All bands of a zone cross in one point: the zone axis.
2. **Measure the angle.** The distance between that point and the beam, times the scale of the camera, is the angle.
3. **Solve for α and β.** The exact geometry of the double-tilt holder turns that angle into two holder settings.

## Start

**Windows:** install [Python](https://www.python.org/downloads/) 3.11, 3.12 or 3.13, download this repository and double-click `launch.bat`.
The first start installs the packages and needs internet. If nothing opens, run `launch.bat --console` to see the reason.

**Linux and macOS:**

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python main.py
```

No pattern at hand? Open the folder `examples`: simulated GaAs patterns at four zone axes and real FluCam patterns ([what is there](examples/README.md)). Or open the tab **Digital twin**, press **New lamella**, then **Open this image in Align**.

## Align a real pattern

1. **Open image**, or drop a file on the window: `.emi`, `.ser`, TIF, PNG, JPG, BMP, WEBP or NPY.
2. Check **alpha and beta** on the left. They come from the file or its name (`alpha_+2.25_beta_+4.53`, or `-526 +288` for −5.26°, +2.88°). They are only shown and cannot be typed. Without them the program gives only the total angle.
3. Choose the **crystal**. *Add CIF* adds your own: the `.cif` file is copied into the folder `crystals` and stays in the list.
4. Check the red ✕ (zone axis) **and the blue +** (beam). If one is not in its place, use *Set pole by hand* or *Set beam by hand*.
5. Tilt the holder to the answer in steps of a few degrees and keep the same spot under the beam. Take a new pattern and repeat.

**Two answers** mean that it is not known whether this camera is mirrored. Try the first. If the zone axis is still several degrees away, use the second.

*Save result* writes the numbers and the marked picture into the folder `results`.

## Other zone axes

Type a zone such as `1 1 1`. The table and the map show the settings for all equivalent axes and which ones the holder can reach. Set the **α and β limits of your holder** at the top right (±30° until you change them). They are remembered and also used in the Align tab.

## Digital twin

![The digital twin](docs/digital_twin.png)

A virtual microscope that hides the true tilt of a lamella, so that the program can be tested.

| Patterns from | What you get |
|---|---|
| **TEM-view** | Large-angle CBED computed by TEM-view, the simulator of Roberto dos Reis. The angles can be found up to about 6° off axis. |
| **Our simulation** | Kikuchi-like patterns with simplified brightness, made to resemble one real camera. |

**New lamella** hides a random tilt. **Open this image in Align** finds the angles, and **Move the twin here** tilts the twin. **Show the true answer** compares. **Run to the zone axis** does the whole loop alone.
Images are saved in `twin_images`. The true answers are in `truth.csv` beside them, and the program does not read that file.

## Cameras

The total angle works for any image with a known scale and voltage. For α and β the program must know the camera. It knows two and chooses by itself:

- a FluCam at 300 kV, for one camera length and lens mode;
- the camera of the 200 kV GaAs simulations of the hackathon.

For another camera, take at least four patterns of one spot at known tilts, with both α and β changed. `calibrate_camera` in `kikuchialign/app/engine.py` turns them into a profile for the folder `profiles`; add its file name in `load_profiles`.

## What was tested

| Test | Result |
|---|---|
| 40 simulated lamellae (TEM-view), closed loop | all within 0.1° of the zone axis |
| 21 simulated GaAs patterns at four zone axes, not used for the calibration | typical error 0.03°, largest 0.08° |
| 20 more such patterns with other holder angles | 17 within 0.06°; the other three 0.4°, 0.4° and 0.9° off, without a warning |
| 6 measured FluCam patterns, each predicted from the other five | answers for α agree within 0.1° |

## Limits

- The program can misplace the beam or the zone axis by a few pixels without a warning. Always look at the + and the ✕ before you tilt.
- The loop was closed only on the digital twin, not on a real microscope.
- The FluCam was calibrated at a single β. Its answer for β is not proven, so two answers are shown.
- Si, GaAs and Al fit the same patterns. The names of the bands depend on the crystal you choose.
- Strong bright and dark band edges can shift the zone axis by about 3 % of its distance. The error given by the program does not include this.
- JPG compression can shift it too.

## Folders

| Folder | Content |
|---|---|
| `kikuchialign/app` | window, digital twin tab, and `engine.py`, which connects all steps |
| `kikuchialign/files` | reading images and scale bars, enhanced view |
| `kikuchialign/diffraction` | finding bands and zone axes, naming planes |
| `kikuchialign/optics` | beam centre, camera model, camera calibration |
| `kikuchialign/mechanics` | holder rotations, solving for α and β |
| `kikuchialign/controller` | closed loop with safety limits, used only by the digital twin |
| `kikuchialign/digital_twin` | crystal model, simple simulator, virtual holder |
| `crystals`, `profiles` | CIF files, camera profiles |
| `examples` | simulated and measured GaAs patterns to try |
| `temview` | TEM-view by Roberto dos Reis |
| `tests` | `pip install pytest`, then `python -m pytest -q tests` |

## Team

- Seyed Aref Golsorkhi ([@Golsorsf](https://github.com/Golsorsf))
- Ayobami Alice Oladipo ([@Bambam-Alice](https://github.com/Bambam-Alice))
- Yuval Noiman ([@YuvalNoiman](https://github.com/YuvalNoiman))

## License

KikuchiAlign is under the MIT license. **TEM-view in the folder `temview` is for noncommercial use only.** See `THIRD_PARTY.md`.

If you use the TEM-view patterns, please cite: dos Reis, R. (2026). *Seeing with Electrons (TEM-view)*. Zenodo. https://doi.org/10.5281/zenodo.24124292
