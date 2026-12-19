# Zone Axis Navigator

A browser workbench for challenge 1.28 of the Machine Learning for Microscopy Hackathon 2026. From one Kikuchi pattern of GaAs or AlGaAs it finds the crystal orientation, says whether the pattern can be aligned and on which zone axis, marks the bands and poles, and says how far to tilt α and β, with an uncertainty. It also has a 3D orientation view, a practice microscope (digital twin), a tilt-series view for stage calibration, a user manual and a chat assistant.

The finished page is `../Kikuchi_alignment_studio.html`. It is one file (11 MB) and needs no installation.

Live: **https://kshitijbagga.github.io/zone-axis-navigator/** (GitHub Pages serves the same file; `index.html` forwards to it). On the public page the Claude agent works with an API key pasted into Claude settings; the local bridge only applies when you run it yourself.

## Open it

Double-click `Kikuchi_alignment_studio.html`, or drag it into Chrome, Edge or Firefox. It works without internet. Example 1 is loaded and analysed on start.

### Two models

The switch at the top right chooses the model.

| Model | From | What it does |
|---|---|---|
| **All zone axes** (default) | `Kikuchi_GaAs_all_zone_axes.ipynb` | Reads the full crystal orientation from any pattern. Lists every zone axis of 10 families (<001>, <011>, <111>, <112>, <012>, <013>, <122>, <113>, <123>, <133>) with the exact α and β that put it on the beam, says which ones the holder can reach, and gives the tilt to the chosen one. |
| **[110] only** | `Kikuchi_110_v2.ipynb` | The original dictionary fit within 8° of [110], with its own uncertainty, neural network and camera-rotation search. |

On the measured examples both models give the same tilt to [110] within a few hundredths of a degree.

### Views

| View | What you do there |
|---|---|
| **Analyse** | Pick one of the seven measured examples, or open or drop your own FluCam image (uncompressed TIFF, PNG or JPEG). The panel says **Aligned**, **Alignable**, **Out of reach** or why there is no trusted answer, names the target zone axis, and gives the tilt with its ± uncertainty. **Target zone axis** lists every zone axis within reach; pick another to aim for it. Bands of five families and the zone-axis poles are drawn on the pattern. Save a JSON report or copy the result. |
| **Orientation** | The crystal as the beam sees it in 3D (drag to turn, *Along the beam*, *Fly through* to the target), Bunge Euler angles and the beam direction, an inverse pole figure, a stage map of every reachable zone axis (click one to make it the target), and the list of bands in the pattern. |
| **Practice** | A simulated microscope. With all zone axes, the sample is near [110] or randomly oriented, and you choose the zone-axis family to align on. Tilt with the pad or the arrow keys, take the suggested move, or let auto-align do it. A "faulty β" option makes β move 4.6 times too far, as in the hackathon data, and the app learns the real gain. |
| **Tilt series** | Analyse many files at once, or the examples. Every row is measured against the same zone axis. Patterns at one β are used to calibrate the α direction and scale. Export a CSV. |
| **Manual** | 22 sections: quick start, the two models, alignability, the Orientation view, reading the result, uncertainty, rejected patterns, method, tested accuracy, limits, glossary. It prints cleanly. |

**Instrument settings** (top right) holds the camera scale, beam disc radius, camera rotation, α direction, α scale, the search range and search method of the [110] model, and the **holder limits** in α and β (assumed ±30°; set your holder's values). The defaults belong to the hackathon FluCam data at 300 kV.

The **sun/moon switch** in the top right corner changes between the light and the dark theme. Until it is used, the page follows the computer's setting; the choice is then remembered in that browser.

## The chat

The switch above the chat chooses who answers.

- **Offline** (default): a scripted assistant that runs in the browser.
  - It answers questions such as "is this alignable?", "which zone axes can I reach?", "which way do I tilt?", "how sure are you?", "why was it rejected?" and "what are the Euler angles?".
  - It carries out commands such as "target <112>", "align to [1 2 3]", "target the nearest", "show the orientation", "fly through", "use the [110] model", "random sample", "auto align", "load example 3" and "move beta by -0.5".
  - Anything else about the app, it looks up in the manual. A one-word or vague message gets "Did you mean…?" buttons.
  - Questions outside the app (the weather, the band gap, other materials, condenser or stigmator alignment, the cost of Claude) get a short, honest "this app does not cover that", never a guessed answer.
  - To see what it understands, type **help** or press the **What can I ask?** chip. Nothing leaves the computer.
- **Claude agent** (optional, online): Claude answers free questions and operates the app with 19 tools.
  - It can open examples, switch the model, choose the target zone axis, open the orientation view, change overlays, look at the pattern view, drive the practice microscope, run the tilt series and save files.
  - Five actions wait for you to click **Allow**: changing settings, changing the search method, resetting settings, searching the camera rotation and applying a calibration.
  - It cannot open your files; it shows a button for you to choose one.
  - **Stop** ends a running answer.

### Connect the Claude agent

> [!WARNING]
> **The Claude agent needs your own Claude API key** (or the local bridge with your own Claude sign-in). No key is included in this repository or the live app, and requests are billed in tokens to the account of the key. Everything else in the app, including the offline assistant, works without one.

Either way needs internet and a Claude Console account (separate from a claude.ai subscription).

1. **Local bridge (recommended).** The key stays out of the browser:
   ```
   cd gui/agent
   npm install
   ant auth login        # or set ANTHROPIC_API_KEY
   node bridge.mjs       # then open http://127.0.0.1:8787
   ```
   The bridge serves the page and passes its requests to the Claude API with the computer's sign-in. It listens on 127.0.0.1 only and refuses requests from other web pages.
2. **API key in the page.** Click **Claude settings** and paste a key from the Claude Console. It is kept until the tab closes, unless you tick **Remember**.

Model: Claude Opus 5.5 at medium effort by default; Sonnet 5.5, Haiku 5.5 and low or high effort can be chosen in Claude settings. Server-side refusal fallback is on for Opus and Sonnet.

**What is sent to Anthropic:** your messages, the app state (result, orientation, settings, file names) and, when Claude looks, the pattern view as an image. The image files themselves are not sent. In offline mode nothing is sent.

## What the analysis uses

The studio is built from the pipeline files named in [`sources.json`](sources.json).

### All-zone-axes model

| Item in this folder | Used by the studio? |
|---|---|
| `abtem_patches.npz.zip`, seven abTEM patches | **Yes.** The build stitches them into the master pattern over the symmetry unit, as the notebook does (1401 × 1401, clipped to [−6, 8]). It is stored in the page at 8 bits over [−3.5, 8], with an RMS error of 0.013 on a pattern of standard deviation 1. The page rebuilds the 9,794-direction ring dictionary from it on first use (about 2 s, in a background worker). |
| `cnn_all_orientations.pt.zip`, ring-convolution network | **Yes.** The trained network runs on every pattern and narrows the search to its 12 best classes, as in the notebook. Batch norm is folded in and the weights are stored at 16-bit precision. The logits stay within 0.003 of the original, with the same top class on all 56 test patterns. |
| `abtem_test_patterns.npz.zip`, 56 held-out test patterns | Used to measure the accuracy (below, and `python gui/build.py --check`); not loaded by the page. |
| `Kikuchi_GaAs_all_zone_axes.ipynb` | Its functions were ported to the browser (`orient.js`) and to a numpy/scipy reference (`net/axes_ref.py`) used to check the port. Not read by the build. |
| `GaAs_001.xsf` … `GaAs_123.xsf` | Not used. The 3D view builds its crystal block from the zinc-blende lattice. |

The `.zip` names are what the folder holds; the files are plain `.npz` and PyTorch archives, read as they are.

### [110] model

| Item in this folder | Used by the studio? |
|---|---|
| `kikuchi_masters.npz`, GaAs abTEM master pattern | **Yes.** The dictionary every pattern is matched against, band-passed as in the notebook and stored at 8 bits (correlation 0.9998 with the notebook's version). The AlGaAs master is not included: the fitted tilt differs by less than 0.01°. |
| The seven measured FluCam examples | Yes, embedded in the page, and analysed by both models. |
| `kikuchi_cnn.pt`, neural network | **Yes.** Runs on every pattern (about 0.06–0.1 s), weights exported to `netw.js` at 16-bit precision. |
| `kikuchi_abtem_test.npz` | Used to measure the accuracy; not loaded by the page. |

The Claude agent does not compute anything about the pattern. Every number it gives comes from the analysis above.

### Tested accuracy

**All zone axes.** The browser engine was run on the notebook's 56 held-out abTEM patterns: 8 around each of <001>, <103>, <110>, <111>, <112>, <113> and <123>, half GaAs and half AlGaAs, up to 4° from the axis.

| | Browser | Notebook |
|---|---|---|
| Accepted | 53 of 56, none wrong | 53 of 56 |
| Beam-direction error, median | 0.023° | 0.023° |
| Beam-direction error, largest | 0.177° | 0.176° |
| Network alone, median | 1.40° | 1.40° |
| Reported uncertainty, median | 0.019° | 0.020° |
| True error below twice the reported one | 75% | 77% |

A pattern takes 1.2–2 s in the browser, against about 6 s in the numpy reference. On the six trusted measured examples, the all-zone-axes model and the notebook agree within 0.06° in distance from [110] and 0.03° in tilt.

**Practice microscope (digital twin).** In a test of 16 random samples, with targets from every family and half of them on the faulty β stage, all 16 reached their target in 2 to 7 moves. The true remaining distance was 0.02°–0.18°.

**[110] model**, on the 36 held-out abTEM test patterns of known tilt:

| Method | Median error | Worst error | Found |
|---|---|---|---|
| Full dictionary search (default) | 0.06° | 0.11° | 35 of 36; the one at 8.3° was refused |
| Neural network alone | 0.16° | 0.38° | 36 of 36 |
| Network first, then local fit | 0.06° | 0.11° | 36 of 36 |

### One addition to the notebook's method

Close to a symmetric zone axis such as <001>, two orientations can fit a single pattern almost equally well, and the pattern is rejected. In the practice microscope, the stage move predicts the new orientation. When that prediction fits as well as the best candidate, the studio takes it and says *tracking (the stage move settles an ambiguity)*.

Without this, auto-align stopped at such an axis in 2 of the first 3 random practice runs. Patterns you open yourself are read exactly as in the notebook.

## Folder contents

| File | Role |
|---|---|
| `shell.html` | Page template with markers where the parts below are inserted |
| `styles.css` | Look of the page, light and dark |
| `orient.js` | All-zone-axes engine: master lookup, clean-up, ring-FFT dictionary, network, Nelder–Mead fit, double-tilt geometry, bands, Euler angles, digital twin. Runs in a Web Worker |
| `axes_data.js` | Master pattern and network weights of the all-zone-axes model (6.3 MB), made by `net/export_axes.py` |
| `axes_app.js` | Interface of the all-zone-axes model: result panel, overlays, Orientation view, practice twin, model switch |
| `engine.js` | [110] engine from `Kikuchi_tilt_assistant.html`: beam fit, clean-up, dictionary search, simplex fit, simulator, TIFF reader |
| `data.js` | [110] master pattern and the seven examples (1.4 MB) |
| `netw.js`, `nn.js` | Weights and forward pass of the [110] network |
| `sources.json` | Which pipeline files the page is built from, and the default instrument settings |
| `net/` | Export and test scripts. All zone axes: `axes_ref.py` (the notebook's code without PyTorch, used to check the browser port), `export_axes.py` (writes `axes_data.js`), `bench_axes.py` / `bench_axes.js` (measure the accuracy). [110] model: `read_pt.py`, `export_net.py`, `export_master.py`, `benchmark.py` / `benchmark.js` do the same |
| `manual.js` | User manual and the [110] accuracy benchmark |
| `app.js` | Interface: analysis, drawing, practice, tilt series, settings |
| `assistant.js` | Offline assistant: commands, questions, out-of-scope topics, manual search |
| `assistant_cases.js` | Self-test of the offline assistant: 68 messages and where each should go; open the page with `#test-assistant` to run it |
| `agent.js` | Claude agent: tools, approval cards, streaming tool loop |
| `vendor/anthropic-sdk.js` | Anthropic TypeScript SDK bundled for the browser |
| `agent/` | `build-sdk.mjs` makes the SDK bundle; `bridge.mjs` is the local bridge |
| `build.py` | Exports changed pipeline files, then joins everything into `../Kikuchi_alignment_studio.html` |

### Rebuild the page

```
python gui/build.py            # from the files named in gui/sources.json
python gui/build.py --check    # and measure the accuracy of both models (needs Node.js, and scipy for the all-zone-axes test)
```

### Use new pipeline files

When a notebook produces new files, name them in `gui/sources.json` and rebuild:

```json
{
  "masters": "kikuchi_masters.npz",
  "master_key": "gaas",
  "network": "kikuchi_cnn.pt",
  "test_patterns": "kikuchi_abtem_test.npz",
  "instrument": { "scale": 0.3846, "probe": 30.2, "phi": 171.7, "arot": 10.4, "asc": 0.961 },
  "axes_patches": "abtem_patches.npz.zip",
  "axes_network": "cnn_all_orientations.pt.zip",
  "axes_test_patterns": "abtem_test_patterns.npz.zip"
}
```

- Paths are relative to the main folder. PyTorch is never needed. The [110] files need only numpy; re-exporting the all-zone-axes master pattern needs scipy.
- The build compares checksums. A file whose contents changed is exported into the page; an unchanged one is left alone, so the same files always give the same page.
- `instrument` sets the defaults of Instrument settings. Browsers that saved their own settings keep them until **Reset** in that dialog.
- Run with `--check` after any change. It also runs the assistant self-test in headless Chrome or Edge (skipped if neither is installed), and update the accuracy figures in `manual.js`, `assistant.js` (`AXB`) and this README if they move.
- The page shows what it was built from: ask the assistant "which files is this built from?" or see **Manual → Files and formats**.

What a file swap cannot cover:

- **A network with different layers.** Both exporters check the layer list and stop with a message. The forward passes (`nn.js`, and `cnnForward` in `orient.js`) then need the new layout.
- **A changed clean-up, ring layout, dictionary grid or accept rule.** These live in `orient.js` (all zone axes) and in `engine.js` / `app.js` ([110]), which must be changed to match. For the all-zone-axes model, also change `net/axes_ref.py`, which the port is checked against.
- **Master patterns on another grid.** The [110] page expects 561 × 561 points over ±0.28 rad around [110]; the all-zone-axes build expects the seven patches of the notebook.

Only to update the bundled SDK:

```
cd gui/agent
npm install
npm run build
```

`gui/agent/node_modules` (about 34 MB) is only needed for these two commands and for the bridge. Leave it out of a submission zip; `npm install` recreates it.

## Limits

- **β is provisional.** In the hackathon data the recorded β values do not follow the pole movement. Make a first β move of about 0.5° and scale later moves by what you see.
- **The holder limits of ±30° are assumed.** Set your holder's limits in Instrument settings. Reach is judged from the stage tilt in the file name, or from α = β = 0 when there is none.
- The all-zone-axes model was trained and tested on GaAs and AlGaAs patches near seven zone-axis families, within 4° of the axis. The [110] model works within 8° of [110] (9.5° with the network first).
- The networks were trained only on simulated patterns at the hackathon camera settings.
- The practice microscope is a simulation; no real stage is moved.
- The Claude agent has been tested only in headless Chrome, against a local fake API that replays scripted answers. The tool loop, approvals, Stop, error handling and the new zone-axis tools worked there. It has not yet been run against the real Claude API.
- The offline assistant is scripted and does not understand everything; it says so when it is unsure.
