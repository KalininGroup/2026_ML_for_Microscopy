"""Build the presentation package (ZIP + manifest) from the committed state (D-045; second version D-046).

The package holds the finished delivery material only: abstract, video script and slides, the six
final figures, the summary result with its protocol, the README, the submission checklist and the
manifests of the two submission copies. Files are copied byte for byte under their repository
paths; nothing is rebuilt, no label is read and no figure is redrawn. The package is for an
internal review of presentation: it contains slides and figures that show the organisers' AFM
image and held-out choices, and building it authorises no publication.

    python scripts/make_presentation_package.py
"""
import json
import re
import struct
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from make_submission_export import EMAIL, LOCAL_PATH, NEVER, PER_STEP_KEYS, ROOT, SECRET, git, label_like_arrays, sha256

NAME = "BeyondVision_Final_Presentation_v2"
MANIFEST = "PRESENTATION_MANIFEST.md"
RECORD = "docs/reviews/presentation/PRESENTATION_MANIFEST_v2.md"      # the record of version 1 is kept beside it
FORBIDDEN_PREFIX = ("data/", ".venv/", "venv/", ".git/", ".pytest_cache/")
FORBIDDEN_SUFFIX = (".pkl", ".pickle", ".ibw", ".zip", ".npy", ".npz", ".pem", ".key", ".pyc")
PROFILES = ("restricted", "public")

AGG, AFM, HELD = "aggregate numbers only", "shows the organisers' AFM image", "shows the AFM image **and** held-out choices"

# (file, title printed on the figure, what it shows, conclusion it supports, content class, inputs needed to redraw it)
FIGURES = [
    ("final_accuracy_locked.png", "Held-out prediction: all three GPT traces above chance; gpt2 is the most predictable",
     "Top: top-1 hits of 30 held-out decisions per trace with nominal Wilson 95 % intervals, for the frozen prediction model "
     "(filled dot, the pre-specified primary endpoint), the explanation model, the best single-feature rule found on steps 0–69 and "
     "the organisers' example reward (largest mean intensity); chance is 1.5 of 30. Bottom: the place of the chosen candidate in the "
     "prediction model's ordering of the 20.",
     "The frozen prediction models score 6, 7 and 14 of 30 (20 %, 23 %, 47 %) against 5 % chance; all three pass the pre-specified "
     "one-sided binomial test at 0.05 / 3. The gap between `gpt2`'s 14 / 30 and the organisers' baseline (9 / 30) was not tested. "
     "Same image, unseen candidate sets — not new image content.",
     "held-out choices as a histogram of model ranks (lower row); no image content", "summary result; lower row needs the per-step file"),
    ("final_contrasts_locked.png", "The four statements fixed in advance all hold on the held-out decisions",
     "The four pre-specified directional comparisons: held-out estimate with its Bonferroni-adjusted 98.75 % bootstrap interval, "
     "next to the development estimate with its nominal interval.",
     "All four met their held-out criterion: separate vs shared weights for `gpt0`/`gpt1` +0.41 nats per decision [0.18, 0.63]; "
     "`gpt0` curvature-feature ablation +0.40 [0.14, 0.67]; `gpt2` edges-family ablation +0.60 [0.10, 1.09]; `gpt0` model on `gpt2`'s "
     "choices, mean rank − 0.5 = −0.29 [−0.39, −0.16]. Incremental predictive information, not a causal or physical attribution.",
     AGG, "summary result and DEV summaries"),
    ("final_reward_functions.png", "Reward functions of the three GPT traces — explanation models",
     "Coefficients of the 11 standardised patch-content features (four families) of each trace's explanation model, fitted on steps "
     "0–69, with the 95 % range over 300 bootstrap refits of the whole pipeline (stability); held-out top-1 in each panel title.",
     "`gpt0` behaves as if it prefers a positive-curvature proxy (dark valleys, band edges); `gpt1` smoother patches that are bright "
     "relative to their own range (families and direction only); `gpt2` fine-scale edges with lower spread, both measured on the patch "
     "rescaled to its own range. Read families and direction, not single coefficients.",
     AGG, "freeze records and DEV summaries"),
    ("final_preference_maps.png", "What each trace behaves as if it values, mapped onto the AFM image — with its held-out choices",
     "The AFM image and, per trace, the content utility of the 20 × 20 window centred at every pixel under the explanation model, as a "
     "percentile among all windows (darker = higher); circles mark the centres of the 30 candidates the trace chose on steps 70–99.",
     "Each trace's held-out choices tend to lie where its own utility map is high, and the three maps differ. Utility of a patch, not "
     "a choice probability: a choice depends on the 19 rivals offered with it.",
     HELD, "raw data and the per-step file (local only)"),
    ("final_chosen_vs_predicted.png", "Chosen patch against the frozen model's first choice — the first twelve held-out decisions of each trace",
     "For steps 70–81 of each trace, in order and without selection: the chosen patch above the prediction model's first choice; a "
     "coloured frame marks agreement, \"#k\" gives the chosen candidate's place among the 20.",
     "Shows what hits and near misses look like; an illustration of the accuracy result, not separate evidence.",
     "shows the organisers' patches **and** held-out choices", "raw data and the per-step file (local only)"),
    ("final_transfer_locked.png", "Only the own-model point estimates are above chance",
     "Mean rank (minus 0.5) that each trace's frozen prediction model gives the candidates each trace chose, 3 × 3, held-out with "
     "nominal 95 % bootstrap intervals and development values as diamonds.",
     "Own-model estimates +0.31, +0.29, +0.36; the six cross-trace estimates lie between −0.29 and −0.03. Descriptive except one "
     "cell (`gpt2`'s choices under the `gpt0` model); two cross-trace intervals include zero. Predictive heterogeneity between runs, "
     "not evidence about prompts, objectives or the absence of any shared preference.",
     AGG, "summary result and DEV summaries"),
]

# (file, what is on the slide, content class)
SLIDES = [
    ("01_title.png", "Title and research question; the AFM image with the 20 candidate windows of one development decision, the 20 "
     "patches, and the picks of `gpt0` (blue) and `gpt1` (orange) on that decision; four facts of the task",
     AFM + ", 20 patches, candidate positions and two development-step choices"),
    ("02_model.png", "Patch → features → weighted utility → softmax → choice, with both formulas", "schematic, no data"),
    ("03_protocol.png", "70 development and 30 held-out decisions; freeze → evaluate once → report everything", "schematic, no data"),
    ("04_accuracy.png", "Three tiles: 20.0 %, 23.3 %, 46.7 % with counts, Wilson intervals, chance and the organisers' baseline", AGG),
    ("05_rewards.png", "Three cards, one per run: the preference in words, the level of evidence, the held-out ablation value, and "
     "three example windows per run (the windows of the AFM image that the run's model scores highest; label-free model output)",
     "shows nine 20 × 20 windows of the organisers' AFM image; no choice"),
    ("06_maps.png", "AFM image and the three utility maps with each run's 30 held-out picks; recomposed from the panels of the "
     "previous version, which were not redrawn", HELD),
    ("07_contrasts.png", "The four pre-specified comparisons with estimates and 98.75 % intervals, nats and rank on separate scales", AGG),
    ("08_transfer.png", "3 × 3 matrix of mean rank − 0.5, model by run, diverging colours centred on chance; own-model cells and the "
     "pre-specified cell are marked", AGG),
    ("09_limits.png", "Closing slide on a dark background: the message, 3 / 3 and 4 / 4, the contribution, the scope, the team", AGG),
]
# (file, replaces, what is on it)
ALTERNATES = [
    ("01_title_public.png", "01_title.png", "The same layout with a schematic illustration, marked as such: invented positions, blank tiles"),
    ("05_rewards_public.png", "05_rewards.png", "The same cards without the example windows"),
    ("06_maps_public.png", "06_maps.png", "Counts only: of 30 held-out picks, how many the run's model ranked first and in its top 3"),
]

SECTIONS = [
    ("A. Abstract", ["docs/ABSTRACT.md", "docs/abstract/Beyond_Vision_Abstract.docx", "docs/abstract/Beyond_Vision_Abstract.pdf",
                     "docs/abstract/Beyond_Vision_Abstract.html", "docs/abstract/fig1_heldout_accuracy.png", "scripts/build_abstract.py"]),
    ("B. Video", ["docs/VIDEO_SCRIPT.md", *(f"reports/video/{name}" for name, _, _ in SLIDES),
                  *(f"reports/video/{name}" for name, _, _ in ALTERNATES), "reports/video/assets/06_map_panels.png",
                  "scripts/make_video_assets.py"]),
    ("C. Figures", [*(f"reports/figures/{row[0]}" for row in FIGURES), "scripts/make_final_report.py", "scripts/make_figures.py"]),
    ("D. Evidence", ["reports/final_results.md", "reports/locked_eval.json", "docs/FINAL_EVAL_PROTOCOL.md"]),
    ("E. Project and submission", ["README.md", "docs/SUBMISSION_CHECKLIST.md",
                                   *(f"release/BeyondVision_Submission_{p}/SUBMISSION_MANIFEST.md" for p in PROFILES)]),
]
UNTRACKED_OK = tuple(f"release/BeyondVision_Submission_{p}/SUBMISSION_MANIFEST.md" for p in PROFILES)


def members() -> list[str]:
    return [rel for _, files in SECTIONS for rel in files]


def png_size(data: bytes) -> tuple[int, int]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    return struct.unpack(">II", data[16:24])


def words(text: str) -> int:
    """Whitespace-delimited tokens that contain a letter or digit (table rules and bare symbols are not words)."""
    return sum(bool(re.search(r"[A-Za-z0-9]", token)) for token in text.split())


def shots() -> list[dict]:
    rows = re.findall(r"^\| (\d) \| ([\d:]+)–([\d:]+) \| `([^`]+)` \| (.+) \|$", (ROOT / "docs/VIDEO_SCRIPT.md").read_text(), flags=re.M)
    seconds = lambda t: int(t.split(":")[0]) * 60 + int(t.split(":")[1])
    return [{"n": int(n), "start": a, "end": b, "dwell": seconds(b) - seconds(a), "slide": slide, "text": text, "words": len(text.split())}
            for n, a, b, slide, text in rows]


def audit(files: dict[str, bytes], per_step_sha: str) -> dict:
    """The checks of the submission export, applied to the members of this package."""
    blocking, emails = [], {}
    for rel, data in files.items():
        if rel.startswith(FORBIDDEN_PREFIX) or rel.endswith(FORBIDDEN_SUFFIX) or rel in NEVER:
            blocking.append(f"forbidden file: {rel}")
        if sha256(data) == per_step_sha or (rel.endswith(".json") and any(k in data for k in PER_STEP_KEYS)):
            blocking.append(f"per-step content: {rel}")
        if SECRET.search(data):
            blocking.append(f"secret-like string: {rel}")
        if rel.endswith((".md", ".py", ".json", ".html")):
            if LOCAL_PATH.search(data):
                blocking.append(f"local path: {rel}")
            found = sorted({m.decode() for m in EMAIL.findall(data)})
            if found:
                emails[rel] = found
        if rel.endswith(".json"):
            blocking += [f"array that looks like a column of choices: {rel}:{a}" for a in label_like_arrays(json.loads(data))]
    return {"blocking": blocking, "emails": emails}


def manifest(commit: str, files: dict[str, bytes], checks: dict, built: str) -> str:
    abstract = (ROOT / "docs/ABSTRACT.md").read_text()
    pdf = files["docs/abstract/Beyond_Vision_Abstract.pdf"]
    pages = len(re.findall(rb"/Type\s*/Page(?![s\w])", pdf))
    shot = shots()
    narration = sum(s["words"] for s in shot)
    total = sum(s["dwell"] for s in shot)
    pace = [s["words"] / s["dwell"] * 60 for s in shot]
    size = {rel: png_size(data) for rel, data in files.items() if rel.endswith(".png")}
    px = lambda rel: f"{size[rel][0]} × {size[rel][1]}"
    out = ["# Final presentation package, version 2 — manifest", "",
           f"- **Package:** `{NAME}.zip`, built {built} by `scripts/make_presentation_package.py`",
           f"- **Git commit:** `{commit}` (research repository, local, clean working tree; no remote, nothing pushed)",
           f"- **Submission copies:** {checks['exports']}",
           f"- **Files:** {len(files)} + this manifest, {sum(map(len, files.values())) / 1e6:.1f} MB before compression; every file is a "
           "byte-for-byte copy under its repository path (PNG data is not re-encoded; ZIP compression is lossless).",
           "- **What changed since version 1** (D-046): all nine slides redesigned, three alternates without organiser imagery added, "
           "narration rewritten, abstract revised with a result figure, README opening rewritten. **What did not change:** every "
           "number, the six final figures, `reports/final_results.md`, `reports/locked_eval.json`, the protocol and every frozen file. "
           "Nothing was refitted, rescored or re-selected, and the step-by-step file of held-out choices was not opened.",
           "- **Limits of use:** the package contains slides and figures that show the organisers' AFM image and held-out choices "
           "(section 5). Building it authorises no publication, push or submission.", "",
           "## 1. Abstract", "",
           "- Title: **Beyond Vision: Same Image, Different Revealed Preferences** — *Reverse-engineering AI decision-making in "
           "autonomous microscopy*.",
           f"- `docs/ABSTRACT.md` — source; **{words(abstract)} words** ({len(abstract.split())} whitespace-delimited tokens including "
           "markup), figure caption included.",
           f"- `docs/abstract/Beyond_Vision_Abstract.pdf` — **{pages} pages** (A4, Arial 10.5 pt, margins 18 / 19 mm; both pages were "
           "rendered to images and looked at: no overflow, no cut-off figure; the second page is a little over half full). "
           "Printed from the `.html` by headless Chrome.",
           "- `docs/abstract/Beyond_Vision_Abstract.docx` — for upload to Google Docs. Pagination and the placement of the figure in "
           "Google Docs have **not** been checked.",
           f"- `docs/abstract/fig1_heldout_accuracy.png` — Figure 1 ({px('docs/abstract/fig1_heldout_accuracy.png')} px, 300 dpi): "
           "held-out top-1 with Wilson intervals, chance and the organisers' example reward; drawn from `reports/locked_eval.json` alone.",
           "- `scripts/build_abstract.py` — draws the figure and rebuilds the three files (needs pandoc and Chrome).",
           "- Against version 1: unified title; question and findings in the first paragraph; the shared candidate sets of `gpt0` and "
           "`gpt1`; a short paragraph on planted-objective simulations (prediction is not identification); the result table replaced "
           "by one sentence and Figure 1; the statement on held-out data no longer says that labels were not read before the "
           "evaluation, and names the early format audit; internal process (review rounds, test counts) removed.", "",
           "## 2. Video", "",
           f"- `docs/VIDEO_SCRIPT.md` — narration **{narration} words**; shot list {shot[0]['start']}–{shot[-1]['end']} "
           f"(**{total} s**). Pace needed per shot: {min(pace):.0f}–{max(pace):.0f} words per minute, {narration / total * 60:.0f} on "
           "average. It holds the shot table, the continuous narration for a single take, the alternates and recording notes. "
           "**Not recorded.**", "",
           "| # | Slide | Time | Dwell | Words | Pace (wpm) | Narration |", "|---|---|---|---|---|---|---|"]
    out += [f"| {s['n']} | `{s['slide']}` | {s['start']}–{s['end']} | {s['dwell']} s | {s['words']} | {s['words'] / s['dwell'] * 60:.0f} | {s['text']} |"
            for s in shot]
    out += ["", "| Slide | Pixels | On the slide | Content |", "|---|---|---|---|"]
    out += [f"| `reports/video/{name}` | {px(f'reports/video/{name}')} | {what} | {cls} |" for name, what, cls in SLIDES]
    out += ["", "Alternates for a video that may show neither the organisers' image nor held-out picks (replacement sentence for shot 6 "
            "in the script):", "", "| Alternate | Pixels | Replaces | On the slide |", "|---|---|---|---|"]
    out += [f"| `reports/video/{name}` | {px(f'reports/video/{name}')} | `{old}` | {what} |" for name, old, what in ALTERNATES]
    out += ["",
            "**How the slides are made.** `scripts/make_video_assets.py` is the only editable source (no PowerPoint or Keynote file): "
            "matplotlib 3.11, 16 × 9 in at 120 dpi = 1920 × 1080. Font: Arial, with DejaVu Sans as fallback where Arial is missing "
            "(formulas use matplotlib's own math font); section label 17 pt, title up to 40 pt bold, subtitle 22 pt, body 16–34 pt, "
            "hero numbers 76–92 pt, footnote 16 pt. Colours: `gpt0` #257de0, `gpt1` #f47230, `gpt2` #00b894 (fixed per run); text "
            "#191919, secondary #666666, panels #f3f3f3, closing slide #0f1b2d; the transfer matrix uses a separate diverging pair, "
            "#54278f (above chance) to #a6611a (below), with a grey midpoint at chance. Slides 2, 3, 4, 7, 8, 9 and the three "
            "alternates need only the summary files (`--aggregate`); slides 1 and 5 also read the organisers' image; slide 6 is "
            "composed from `reports/video/assets/06_map_panels.png`.", "",
            "## 3. Figures", "",
            "The six final figures in `reports/figures/` are **unchanged** from version 1 (PNG at 200 dpi, DejaVu Sans, sized for the "
            "README and the notebook). They are the detailed evidence; the slides carry the simplified versions. **No vector version "
            "exists.** `scripts/make_final_report.py` draws them (style constants in `scripts/make_figures.py`); both need the "
            "repository's `src/dmf` package and are included for reading, not to be run from this package.", "",
            "| Figure | Pixels | Title on the figure | What it shows | Conclusion it supports | Content | Redrawing needs |",
            "|---|---|---|---|---|---|---|"]
    out += [f"| `reports/figures/{name}` | {px(f'reports/figures/{name}')} | {title} | {what} | {concl} | {cls} | {needs} |"
            for name, title, what, concl, cls, needs in FIGURES]
    out += ["",
            "## 4. Evidence that the numbers must match", "",
            "- `reports/final_results.md` — the table form of the single held-out evaluation (E-030).",
            "- `reports/locked_eval.json` — the summary result. It holds no step-level choice; the step-by-step file is not in this package.",
            "- `docs/FINAL_EVAL_PROTOCOL.md` — approved v1.0, hash-frozen.",
            "- Headline numbers: top-1 6 / 30, 7 / 30, 14 / 30 (p = 0.0033, 0.00057, 4.1 × 10⁻¹¹, unadjusted, against 0.05 / 3); top-3 "
            "14, 15, 21; organisers' baseline 0, 4, 9; contrasts +0.414 [0.180, 0.626], +0.397 [0.140, 0.674], +0.603 [0.101, 1.086], "
            "−0.289 [−0.395, −0.161]; own-model rank +0.31, +0.29, +0.36; cross-run −0.29 to −0.03.", "",
            "## 5. Material derived from the organisers' image or from decision records", "",
            "| Material | Contains |", "|---|---|",
            "| `reports/video/01_title.png` | AFM image; the 20 candidate patches and positions of one development decision; the choices of `gpt0` and `gpt1` on it |",
            "| `reports/video/05_rewards.png` | nine 20 × 20 windows of the AFM image, chosen by model utility; no choice |",
            "| `reports/video/06_maps.png`, `reports/video/assets/06_map_panels.png` | AFM image; positions of the 30 held-out choices of each run |",
            "| `reports/figures/final_preference_maps.png` | AFM image; positions of the 30 held-out choices of each run |",
            "| `reports/figures/final_chosen_vs_predicted.png` | organisers' patches; the chosen candidate of held-out steps 70–81 of each run |",
            "| `reports/figures/final_accuracy_locked.png` | lower row: distribution of the chosen candidates' model ranks (no image content, no step identity) |",
            "| Everything else, including the three `*_public.png` alternates and the abstract with its figure | aggregate statistics only, or schematic illustrations marked as such |",
            "",
            "Not in the package: raw data, `reports/locked_eval_per_step.json`, notebooks, model source code, research logs. Whether the "
            "first five rows may be shown outside the judging process depends on the organisers' data-sharing terms, which have not been "
            "established. The `public` submission copy leaves them out.", "",
            "## 6. Still to be done by a person", "",
            "- Record the video with the nine slides (or the alternates) and the narration; check length and legibility at 1080p.",
            "- Upload the `.docx` to Google Docs; check that it stays within two pages and that the figure and the formulas display well.",
            "- Confirm the submission portal, formats, deadline and the data-sharing terms; choose the `restricted` or `public` copy.",
            "- Add the repository or folder link to the abstract and to the last slide (or as a caption) once it exists.",
            "- Push or upload the chosen copy, and submit.", "",
            "## 7. Known presentation and submission issues", "",
            "1. **Slide 6 was recomposed, not redrawn.** Redrawing the maps needs the step-by-step file of held-out choices, which is not "
            "opened for presentation work. The four panels are the ones rendered for version 1, placed pixel for pixel in the new "
            "layout; the three medians (79 %, 80 %, 90 %) are the values printed on that version. The maps could therefore not be enlarged.",
            "2. **Figure 1 of the abstract is at the foot of page 1**, directly after the sentence that cites it, not on page 2. Page 2 "
            "has free space, so a later edit that lengthens page 1 moves the figure over without breaking the two-page limit.",
            f"3. **The abstract is longer than version 1** ({words(abstract)} against 713 words) because of the simulation paragraph, the "
            "figure caption and the statement on held-out data. It is still two pages at 10.5 pt; the font was not reduced.",
            "4. **Formulas in the abstract use Unicode subscript characters**, so that they survive the conversion to Word and Google "
            "Docs; the spacing of the *j* subscript is slightly loose in the PDF.",
            "5. **Fonts:** slides and abstract are in Arial; the six final figures remain in DejaVu Sans. On a machine without Arial the "
            "slide script falls back to DejaVu Sans and line breaks may differ.",
            "6. **Run names:** the slides print GPT0, GPT1, GPT2; the abstract, README and figures print gpt0, gpt1, gpt2 (the file names "
            "of the data).",
            "7. **Slide 5 now shows the organisers' image** (nine small windows), so three slides, not two, depend on the data-sharing "
            "terms; each has an alternate.",
            "8. **No repository link** appears in the abstract, the README or the last slide: the location is undecided. The last slide "
            "says \"link in the submission\" and shows no address or code.",
            "9. **No statement on AI tools was added** to the abstract, the video or the slides, as instructed; the research records "
            "that document the tools are unchanged in the repository.",
            "10. **No vector versions** of the figures; three of the six can only be redrawn where the raw data and the step-by-step file are.",
            "11. The README and the checklist refer to files that are in the repository but not in this package (notebooks, logs, code).", "",
            "## 8. Checks on this package", "",
            f"- Working tree clean at `{commit[:7]}`; every member except the two submission-copy manifests is a tracked file and equals "
            "its committed content.",
            f"- {checks['slides']}",
            "- No raw data, no per-step file (also checked by content hash), no virtual environment, `.git` or cache; no secret-like "
            "string; no local user path; no JSON array that looks like a column of choices (30, 70 or 100 integers in 0–19).",
            "- E-mail-like strings (listed, not blocking): " + ("; ".join(f"`{rel}`: {', '.join(found)}" for rel, found in checks["emails"].items()) or "none")
            + (" — the organiser's contact address as printed in the official challenge README, quoted by the export audit." if checks["emails"] else "."),
            "- The archive is reopened after writing: CRC test, member list and SHA-256 of every member compared with the source file.", "",
            "## 9. File list", ""]
    for title, rels in SECTIONS:
        out += [f"**{title}**", "", "| File | Bytes | SHA-256 |", "|---|---|---|"]
        out += [f"| `{rel}` | {len(files[rel])} | `{sha256(files[rel])}` |" for rel in rels]
        out += [""]
    return "\n".join(out)


def main() -> None:
    if git("status", "--porcelain").strip():
        raise SystemExit("working tree is not clean: commit first, the package is built from committed files")
    commit = git("rev-parse", "HEAD").strip()
    tracked = set(git("ls-files").splitlines())
    rels = members()
    assert len(rels) == len(set(rels))
    for rel in rels:
        if rel not in tracked and rel not in UNTRACKED_OK:
            raise SystemExit(f"{rel} is not a tracked file")
    files = {rel: (ROOT / rel).read_bytes() for rel in rels}

    for profile in PROFILES:
        text = files[f"release/BeyondVision_Submission_{profile}/SUBMISSION_MANIFEST.md"].decode()
        if commit not in text:
            raise SystemExit(f"the {profile} submission copy was not built from {commit[:7]}: rebuild it first")
    exports = f"both rebuilt from this commit (`{commit[:7]}`); their manifests are in this package."
    names = [name for name, _, _ in SLIDES] + [name for name, _, _ in ALTERNATES]
    sizes = {png_size(files[f"reports/video/{name}"]) for name in names}
    assert sizes == {(1920, 1080)}, sizes
    assert [s["slide"] for s in shots()] == [name for name, _, _ in SLIDES], "shot list and slide files disagree"

    per_step_sha = json.loads(files["reports/locked_eval.json"])["per_step_file"]["sha256"]
    found = audit(files, per_step_sha)
    if found["blocking"]:
        raise SystemExit("package refused:\n  " + "\n  ".join(found["blocking"]))

    built = datetime.now(ZoneInfo("Europe/Stockholm")).isoformat(timespec="seconds")
    checks = {"exports": exports, "emails": found["emails"],
              "slides": "Nine slides and three alternates, each 1920 × 1080; the nine in the order of the shot list; six final figures "
                        "at their committed resolution."}
    text = manifest(commit, files, checks, built)
    assert not LOCAL_PATH.search(text.encode()) and not SECRET.search(text.encode())

    target = ROOT / f"{NAME}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.writestr(MANIFEST, text)
        for rel, data in files.items():
            z.writestr(rel, data)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        assert sorted(z.namelist()) == sorted([MANIFEST, *rels])
        assert all(sha256(z.read(rel)) == sha256(data) for rel, data in files.items())
        assert z.read(MANIFEST).decode() == text
    record = ROOT / RECORD
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(text)
    print(f"wrote {target}\n  {len(rels) + 1} files, {target.stat().st_size} bytes, sha256 {sha256(target.read_bytes())}\n"
          f"  built from {commit}\n  manifest copy: {RECORD} (commit it)")


if __name__ == "__main__":
    main()
