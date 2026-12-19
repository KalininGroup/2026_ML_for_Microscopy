# CLAUDE.md

Proof of concept for the ML in Microscopy Hackathon 2026, Team Sorby.exe (Team 3): segment basement membranes in lung electron micrographs, then quantify thickness, continuity, interruptions and irregularities. See [README.md](README.md) for setup.

## Git workflow

- Segmentation code lives on `membrane-seg`. Teammates have their own branches; don't change those.
- Never commit or push to `main`. Commit to `membrane-seg`, then open a pull request from `membrane-seg` to `main`.
- Run `git pull` on `membrane-seg` before working and before pushing, because the whole team shares it. Never force-push it.
- Merge PRs with a merge commit, not squash, and never delete `membrane-seg`. Squashing makes the two branches diverge.
- Keep commits small and on one topic. Commit messages are imperative and say why when it isn't obvious.
- Never commit secrets, the full dataset or scratch outputs. `data/` and `outputs/` are gitignored. The final model (`models/`), two example images (`examples/`) and the final results (`results/`) are committed on purpose.
- Clear notebook outputs before committing.

## Dataset facts

Checked against the files in `data/raw/` and against the outputs of `example_basallamina_v1.ipynb`:

- Use the `.nxs` files. Image: `entry1/measurement/event1/image1/image_2d/real`. Mask: the same path under `event2`, with values 0 and 1. Reading them may need `import hdf5plugin`.
- Clean images: 46 TEM (2048 × 2048) and 7 SBF-SEM (4638 × 4068, cols × rows). Masks: 9 TEM and 1 SBF-SEM, in the files named `*_Basal*`. Two are misspelled: one `Basallmina`, one SBF-SEM `Basalamina`.
- **Label leakage:** the image inside an annotated file has the annotation's tint burned in (in one example: mean grey inside mask = 122.9, std = 5.1 vs adjacent tissue mean = 141.5, std = 8.8). Take only the mask from it, and take the image from the clean file with the same ID. The two share a pixel grid.
- **Pixel size varies per TEM image**, from 2.5 to 25.7 nm. The challenge page lists only 15.61 nm. Read it from `axis_i` in each file: TEM stores it in nm, SBF-SEM stores it in µm (0.007 µm = 7 nm) — multiply by 1000 for SBF-SEM.
- **SBF-SEM pixel size is fixed at 7 nm.** The 7 clean SBF-SEM slices come from one 3D volume; the 1 annotated slice is the zero-shot generalisation test.
- The masks cover only about 1–4% of pixels, so pixel accuracy is meaningless. Report Dice, IoU, and clDice (centreline Dice — correct for thin tubular structures).
- The masks were drawn by hand with a few brush widths. They show where the basal lamina is, not how thick it is. Measure thickness from grey-value profiles perpendicular to the skeleton on the clean image (not from the mask width, which is quantised to brush-width steps).

## Train / test split

- **TEM:** train on 05, 11, 17, 26, 28 and 39; test on 38, 44 and 46. 05, 11 and 17 show the same tissue at different zooms, so they stay on the same side. Score the test images once, and never use them to choose a model.
- **SBF-SEM:** the 1 annotated slice is an extra test. Never train on it.
- **No annotation:** 37 TEM and 6 SBF-SEM images.

## Code practices

- Python 3.11+, managed with `uv`. Add a dependency only when code needs it.
- Reusable code goes in modules and scripts. Notebooks are for exploration and figures.
- Use `pathlib`, type hints on public functions, and names that carry units (`thickness_nm`, `pixel_size_nm`).
- Split train and validation by image, never by patch from the same image. Fix and record random seeds.
- Test the measurement code on synthetic masks with known thickness and gaps.
- Look at overlays as well as metrics before claiming that a model works.
- Report only numbers produced by code in this repo. Never invent or estimate results.

## Working guidelines (Karpathy-inspired)

Adapted from [andrej-karpathy-skills](https://github.com/multica-ai/andrej-karpathy-skills) (MIT), which is based on Andrej Karpathy's observations about LLM coding mistakes. They favour caution over speed, so use judgment on trivial tasks.

### 1. Think before coding

Don't assume. Don't hide confusion. Surface tradeoffs.

- State assumptions explicitly. If uncertain, ask.
- If a request has several interpretations, present them instead of picking one silently.
- If a simpler approach exists, say so, and push back when warranted.

### 2. Simplicity first

Write the minimum code that solves the problem.

- No features beyond what was asked, and no abstractions for single-use code.
- No configurability that wasn't requested, and no error handling for impossible cases.
- If 200 lines could be 50, rewrite them.

### 3. Surgical changes

Touch only what you must. Clean up only your own mess.

- Don't improve or refactor adjacent code that isn't broken. Match the existing style.
- Remove imports, variables and functions that your change made unused.
- Mention unrelated dead code instead of deleting it.

### 4. Goal-driven execution

Define success criteria, then loop until they are verified.

- "Fix the bug" becomes "write a test that reproduces it, then make it pass".
- For multi-step work, state a brief plan with a check for each step.
