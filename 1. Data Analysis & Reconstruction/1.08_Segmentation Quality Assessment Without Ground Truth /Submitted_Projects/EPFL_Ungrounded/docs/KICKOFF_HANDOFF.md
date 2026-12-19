# Kickoff handoff

Read this first tomorrow morning. It says what exists, what to do at kickoff, and how to rebuild everything if the
hackathon rules say no code may be written before kickoff.

## 1. State tonight
- Folder: `~/Documents/Hackathon3`. **Not a git repo yet, nothing committed** (on purpose).
- Environment: `uv` is installed on this PC. `uv sync` already built `.venv/` and `uv.lock`.
- Data: downloaded and unzipped in `data/` (about 30 GB with the zips). Layout in `README.md` section 1.4.
- Notebooks (all run top to bottom on this PC):
  - `notebooks/00_subject1_overview` is a walkthrough of the 3 segmentation datasets: each microscope, the files, movies, error types, and what the challenge asks.
  - `notebooks/01_*` hold the first quantitative checks.
  - Executed copies with all outputs and movies are in `results/shared/`. Open them with `uv run jupyter lab`.
- Findings so far: `docs/SUBJECTS.md`, section "First findings".
- Original plan: `docs/PLAN.md`.

## 2. Kickoff morning checklist
1. **Check the rules** for pre-kickoff work. If preparation is allowed, use 3a. If code must be written during the event, use 3b.
2. With Sam, fill in `ROADMAP.md` (area split and owners) and `CONTRACTS.md`.
3a. **Preparation allowed:**
   ```bash
   cd ~/Documents/Hackathon3
   git init -b main && git add -A && git status   # check that no data/ or results/ files are staged
   git commit -m "Project scaffold: rules, roadmap, contracts, overview notebooks"
   # create an empty private repo on github.com, then:
   git remote add origin <url> && git push -u origin main
   ```
   Add Sam as a collaborator. Sam then follows `README.md` section 1 (install uv, clone, `uv sync`).
3b. **Code must be written during the event:** keep this folder as a private reference. Make a new empty folder and
   rebuild it with Claude using the prompts in section 4. The docs and the findings are knowledge, not code, so they can be re-typed.
4. **Data for the laptops:** copy `data/` to a USB drive (subject 1.8 is about 14 GB unzipped).
   On each laptop run `export DATA_DIR=/path/to/usb/data`. Don't count on the site wifi for downloading it.
5. Each person copies `CLAUDE.local.md.example` to `CLAUDE.local.md` and sets `HACK_USER=max` or `HACK_USER=sam`.

## 3. Ground rules (already in CLAUDE.md)
- Nothing is committed or pushed without an explicit go from the human.
- No mention of Claude or AI in commit messages or PR descriptions (no Co-Authored-By trailer).
- No emojis in docs, notebooks or messages.
- One Claude session = one git worktree = one branch. Each person writes only in their own area. One file per task in `tasks/`.

## 4. Prompts to rebuild from scratch (option 3b)
Give these to Claude in order, from an empty folder:
1. "Set up a uv Python project `hack` (src layout) with numpy, pandas, pyarrow, scipy, scikit-image, scikit-learn, tifffile,
   imagecodecs, matplotlib, seaborn, jupyterlab; dev: jupytext, nbstripout, pre-commit. Add .gitignore for data/, results/,
   zips, tifs, parquet, CLAUDE.local.md, and a pre-commit config with nbstripout and check-added-large-files."
2. "Create `src/hack/common/paths.py` (DATA_DIR env var, default ./data; constants for our dataset folders; a `results()` helper
   writing to results/<HACK_USER>/) and `io.py` (memmap-or-read TIFF loader, tiff_info, group `<vol>_pred_<id>.tif` files by volume, dice)."
3. "Write CLAUDE.md for 2 people (max, sam) and several Claude sessions: directory ownership, one worktree per session,
   task files in tasks/ with max = odd ids and sam = even ids, handoff logs in notes/<me>.md, contracts in CONTRACTS.md, no commits
   without an OK, no Claude attribution in commits, no emojis. Add the slash commands /claim, /sync, /board, /handoff."
4. "Write a walkthrough notebook for subject 1.8: how the microscope or experiment works, how the files are
   organised (follow one item through every table or file), movies of the data, what the errors look like, and a table
   of what the challenge asks vs what we have. Keep it explanatory, with few abstract graphs." Then check it against the findings
   in section 5.

## 5. Key facts to carry over (in case you rebuild)
**Subject 1.8 (segmentation QA)**
- FIB-SEM: classes are 0 background, 1 GIS, 2 lamella, 3 cracks/holes, 4 vacuum; pixel size varies (mostly 26 nm, 19.5-54 nm,
  read from the JSON ImageDescription); 28 of 169 images are 16-bit, spread over all 7 batches. The four slot images are identical,
  only the labels differ. **The public source dataset (Zenodo 21804785) must not be used to find the proofread labels.**
  Consensus picks the proofread label 28-36% of the time depending on the agreement measure (chance is 25%). The three models are
  all above 0.99 pixel accuracy; cracks/holes is the hard class. Most images are repeat exposures of the same lamellae: cross-validate
  by look-alike group, not by batch. Details in docs/SUBJECTS.md.
- CryoET: labels are open membrane rings without caps (missing wedge), not filled or hollow spheres. Predictions contain thousands of fragments. Agreement predicts
  Dice vs GT well (Spearman 0.62–0.95).
- Placenta: the predictions under-segment compared with the GT (50–77% tissue vs 85%). Blocky tile artefacts appear in the
  predictions and in the GT. Some predictions are duplicates (WL010, WL011, WL019): deduplicate before scoring agreement.

## 6. Questions for the organisers
- Voxel sizes (cryo-ET, placenta); how the GT was made; whether the 3D predictions come from a few models; how the
  hidden FIB-SEM test set is scored.
- Is preparation before kickoff allowed?
