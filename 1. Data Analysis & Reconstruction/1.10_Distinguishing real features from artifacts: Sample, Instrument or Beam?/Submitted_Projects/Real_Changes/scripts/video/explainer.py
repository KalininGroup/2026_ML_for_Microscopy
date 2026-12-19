"""The explainer video, animated with Manim: spoken text, pictures and timing in one place.

    pixi run --manifest-path scripts/video/pixi.toml video     writes reports/video/explainer.mp4, storyboard.png,
                                                                scene_*.png and VIDEO_SCRIPT.md

Every image, verdict and count shown is read from the challenge data or from reports/. All images are simulated.
"""

import csv
import json
import subprocess
import sys
import tempfile
import textwrap
from itertools import combinations
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from manim import (
    DOWN,
    LEFT,
    ORIGIN,
    RIGHT,
    UP,
    ArcBetweenPoints,
    Arrow,
    Circle,
    Create,
    Dot,
    FadeIn,
    GrowArrow,
    ImageMobject,
    LaggedStart,
    Line,
    MoveToTarget,
    Polygon,
    Rectangle,
    RoundedRectangle,
    Scene,
    Square,
    Text,
    VGroup,
    VMobject,
    Wait,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT_DIR), str(ROOT_DIR / "src")]  # the repository root and the package

from PIL import Image as Pillow  # noqa: E402

from origin.decide import similarity  # noqa: E402
from origin.filters import low_pass  # noqa: E402
from origin.frames import correlation_map, load, margin, move  # noqa: E402
from origin.lattice import fringe_step, fringe_strengths, smear_response  # noqa: E402
from origin.parametric import transformed_pair  # noqa: E402
from scripts.run import CONFIG, ENSEMBLE, HERE, KIT, RESULTS, SYNTHETIC, features, macro_f1, table  # noqa: E402
from scripts.run import CONTESTED as CONTESTED_SPECIMENS  # noqa: E402

SECONDS = 119.5
SUBTITLES = False  # the voice carries the words; True shows each sentence at the bottom
FADE = 0.5  # seconds for a fade-in
FONT = "Helvetica Neue"
BACK, INK, SOFT, PALE, PANEL, EMPTY = "#000000", "#ffffff", "#b4b4b4", "#5c5c5c", "#1c1c1c", "#333333"
BLUE, ORANGE, GREEN, LIGHT_BLUE, GREY = "#3d95f5", "#ff8038", "#00c9a2", "#9dc8f7", "#a0a0a0"
SEEN = {
    "sample": "real sample",
    "instrument": "instrument fault",
    "beam": "beam damage",
}  # our words for their labels
RIGHT_C, WRONG_C = "#2e9b3e", "#e3242b"  # right and wrong answers, apart from the three answer colours
COLOR = {"sample": BLUE, "instrument": ORANGE, "beam": GREEN}

# ---- what is shown
EXAMPLES = {"sample": "case-003", "instrument": "case-011", "beam": "case-025"}  # all graphene, all labelled
CASES = table(KIT / "data" / "cases.csv")
VERDICTS = table(RESULTS / "verdicts.csv")
EVIDENCE = {e["case"]: e for e in json.loads((RESULTS / "evidence.json").read_text())}
SERIES = {cause: load(KIT / "data", CASES[name]) for cause, name in EXAMPLES.items()}
DEFECT, CRYSTAL = (load(KIT / "data", CASES[name]) for name in ("case-073", "case-020"))
DRIFT = load(
    ROOT_DIR / "data" / "synthetic",
    table(ROOT_DIR / "data" / "synthetic" / "cases.csv")["practice-11-003"],
)
CHECKS = ("defect", "fringe_step", "fringe_offset", "drift", "step", "beam")  # in the order they run
DECIDED = [next((c for c in CHECKS if ENSEMBLE.decide(e, CASES[e["case"]])[c] >= 1), None) for e in EVIDENCE.values()]
FLAGGED = {
    group: [DECIDED.count(c) for c in group] for group in (("defect",), ("fringe_offset", "drift"), ("fringe_step",))
}
TEST = [v for k, v in VERDICTS.items() if k not in table(KIT / "data" / "dev_labels.csv")]
SUBMITTED = {cause: sum(v["origin"] == cause for v in TEST) for cause in ("sample", "instrument", "beam")}
VALIDATION = json.loads((RESULTS / "validation.json").read_text())  # the 30 labelled recordings, never tuned on
CHECKED = list(VALIDATION["cases"].values())
COUNT = len(CHECKED)


def kinds_of(group):
    """Correct or wrong, sure or not, for each recording, in display order."""
    found = [("r" if v["ours"] == v["truth"] else "w") + ("s" if v["sure"] == "sure" else "n") for v in group]
    return sorted(found, key=("rs", "rn", "wn", "ws").index)


OURS = sum(v["ours"] == v["truth"] for v in CHECKED)
FALSE_ALARMS = sum(v["truth"] == "sample" and v["ours"] == "instrument" for v in CHECKED)
BASE_FALSE_ALARMS = sum(v["truth"] == "sample" and v["baseline"] == "instrument" for v in CHECKED)
assert FALSE_ALARMS == 0, "the narration says no real sample was called an instrument fault"
BASE = sum(v["baseline"] == v["truth"] for v in CHECKED)
SURE = [v for v in CHECKED if v["sure"] == "sure"]
WRONG_SURE = sum(v["ours"] != v["truth"] for v in SURE)


def challenge_score(answer):
    """The organisers' score: macro-F1 x 100 over all recordings, averaged with the same on graphene and protein."""
    pairs = [(v["truth"], answer(v)) for v in CHECKED]
    hard = [(v["truth"], answer(v)) for v in CHECKED if v["specimen"] in CONTESTED_SPECIMENS]
    return (macro_f1(pairs) + macro_f1(hard)) / 2


CHALLENGE = {
    "ours": challenge_score(lambda v: v["ours"]),
    "baseline": challenge_score(lambda v: v["baseline"]),
    "sample": challenge_score(lambda v: "sample"),
}


def all_frames():
    """All 120 synthetic validation recordings cut to 3, 4 and 5 frames: ours correct, ours correct and sure, baseline
    correct. An instrument fault that starts after the last frame given should be called a real sample."""
    cases, labels = table(SYNTHETIC / "cases.csv"), table(SYNTHETIC / "labels.csv")
    out = {}
    for n in (3, 4, 5):
        name = "evidence.json" if n == 5 else f"evidence-{n}-frames.json"
        evidence = {e["case"]: e for e in json.loads((RESULTS / "practice" / name).read_text())}
        baseline = table(RESULTS / "practice" / ("baseline.csv" if n == 5 else f"baseline-{n}-frames.csv"))
        ours = sure = theirs = 0
        for k, truth in labels.items():
            if int(k.split("-")[1]) < 21:
                continue
            expected = truth["origin"]
            if expected == "instrument" and n <= int(truth["onset"]):
                expected = "sample"
            d = ENSEMBLE.decide(evidence[k], cases[k])
            ours += d["origin"] == expected
            sure += d["origin"] == expected and d["sure"] == "sure"
            theirs += baseline[k]["origin"] == expected
        out[n] = (ours, sure, theirs)
    return out


ALL_FRAMES = all_frames()


def synthetic():
    """The 120 validation recordings (kept out of tuning): our kinds (right/wrong, sure/not), baseline hits."""
    cases, labels = table(SYNTHETIC / "cases.csv"), table(SYNTHETIC / "labels.csv")
    baseline = table(RESULTS / "practice" / "baseline.csv")
    kinds, hits, onsets = [], 0, []
    for e in json.loads((RESULTS / "practice" / "evidence.json").read_text()):
        if int(e["case"].split("-")[1]) >= 21:
            d, truth = ENSEMBLE.decide(e, cases[e["case"]]), labels[e["case"]]["origin"]
            kinds.append(("r" if d["origin"] == truth else "w") + ("s" if d["sure"] == "sure" else "n"))
            hits += baseline[e["case"]]["origin"] == truth
            if truth == "instrument" and d["origin"] == "instrument":  # a fault found: is its first frame right?
                onsets.append(int(d["onset"]) == int(labels[e["case"]]["onset"]))
    return sorted(kinds, key=("rs", "rn", "wn", "ws").index), hits, onsets


SYN_KINDS, SYN_BASE, SYN_ONSETS = synthetic()
FAULTS_FOUND, ONSET_RIGHT = len(SYN_ONSETS), sum(SYN_ONSETS)
SYN_OURS = sum(k[0] == "r" for k in SYN_KINDS)


def baseline_similarity(s_case):
    """The supplied baseline's own reading: each frame's match with frame 1, scaled by how well neighbours match."""
    d = np.load(KIT / "data" / CASES[s_case]["file"])
    f = features(d["frames"], d["stage_nm"], float(CASES[s_case]["pixel_A"]))
    return [1.0, *(np.array(f["match"]) / max(np.median(f["step"]), 0.05))]


def corrected(cause):
    """Frame 1 of an example (moved by the stage log), frame 1 after the one named transformation fitted onto frame 5,
    frame 5, and the method's similarity of frames 1 and 5."""
    s = load(KIT / "data", CASES[EXAMPLES[cause]])
    first_last = list(combinations(range(5), 2)).index((0, 4))
    moved, after, target = transformed_pair(s, CONFIG["stage"], CONFIG["filters"], 0, 4)
    return moved, after, target, float(similarity(EVIDENCE[EXAMPLES[cause]]["free"])[first_last])


CORRECTED = corrected("sample")
SEEN_BY_FIRST = sum(f != 0 for c, f in ENSEMBLE.fold.items() if c.startswith("practice"))  # model 1's synthetic tuning
_SYN = json.loads((RESULTS / "run_record.json").read_text())["scores"][
    "practice, seeds 21-24 (validation, majority vote)"
]
SYN_SCORE = {  # macro-F1 x 100 over all 120 (the graphene + protein average is only for the challenge's 30)
    "ours": _SYN["method"]["all"],
    "baseline": _SYN["baseline"]["all"],
    "sample": _SYN["always sample"]["all"],
}
FEWER = {key: [VALIDATION["frames"][str(n)][key] for n in (5, 4, 3)] for key in ("method", "baseline")}

# ---- the story: scene, part of the story, sentences
ACTS = ["Task definition", "Data", "Method", "Result"]
MISTAKES = [v for v in CHECKED if v["ours"] != v["truth"]]
assert len(MISTAKES) == 2 and all(v["specimen"] == "bio" for v in MISTAKES), "the narration: both frozen protein"
# The speech. Message: a transparent, physics-based method finds the cause far better than the baseline, says when it
# is unsure, and experts can extend it. Story: why it matters -> the idea (mimic the microscope, look at what is
# left) -> how it decides -> does it work -> why trust and extend it -> what we submit.
SCRIPT = {
    "Question": (
        0,
        [
            "When electron micrographs change, a microscopist needs to know why.",
            "Our transparent method finds the cause.",
        ],
    ),
    "Goal": (
        0,
        [
            "There are three possible causes.",
            "Nothing is wrong, and the specimen only moved.",
            "Or the microscope changed, like a focus jump.",
            "Or the beam damaged the specimen.",
        ],
    ),
    "Given": (
        1,
        [
            "We get ninety recordings of five frames.",
            "Thirty come with answers, and sixty we must answer.",
            "A simple baseline sets the bar.",
        ],
    ),
    "Split": (
        1,
        [
            "Six hundred simulated recordings and your thirty tune the method by five-fold cross-validation, "
            "so each of yours is judged by a model tuned without it.",
            "Another hundred and twenty are kept apart from tuning.",
        ],
    ),
    "Measure": (
        2,
        [
            "The key idea is to mimic the microscope, shifting and blurring one frame until it matches another.",
            "What remains is real change in the specimen.",
        ],
    ),
    "Patterns": (
        2,
        [
            "Comparing every frame with every other gives a pattern. All alike means the sample is fine.",
            "A sudden change means the instrument changed, at that frame.",
            "Fading with time implies beam damage.",
        ],
    ),
    "Extras": (
        2,
        ["Other checks catch what the similarity measure does not, such as a bad pixel or drift the stage "
         "did not log."],
    ),
    "Rules": (
        2,
        [
            "Six physics rules are checked in order, and the first that fires decides.",
            "Only thresholds are learned, so every answer traces back to one value.",
            "Close to a threshold, the answer is marked as not sure.",
        ],
    ),
    "Synthetic": (
        3,
        [f"On a hundred and twenty recordings kept apart from tuning, we get {SYN_OURS} right against {SYN_BASE}."],
    ),
    "Result": (
        3,
        [
            f"On your thirty, we get {OURS} right against {BASE}.",
            "Both mistakes by our model were for frozen protein samples.",
        ],
    ),
    "Score": (
        3,
        [
            f"That is a challenge score of {CHALLENGE['ours']:.1f} against {CHALLENGE['baseline']:.1f}.",
            f"On validation, we reach {SYN_SCORE['ours']:.1f}.",
        ],
    ),
    "Onset": (
        3,
        ["Four frames are already enough."],
    ),
    "Recap": (3, ["Every answer names its rule, and experts can add new ones."]),
    "Submission": (
        3,
        [
            f"For your sixty, our model predicts {SUBMITTED['sample']} real samples, "
            f"{SUBMITTED['instrument']} instrument faults and {SUBMITTED['beam']} cases of beam damage. "
            "All code is open and reproducible. Thank you.",
        ],
    ),
}
PAUSE = {"Recap": 6}  # extra words of time: the rows fade in, then stay at least a second
WEIGHT = {name: [len(x.split()) + PAUSE.get(name, 1.5) for x in lines] for name, (_, lines) in SCRIPT.items()}
# with a recorded voice (scripts/video/voice.py speak), each scene lasts as long as its speech
_SPOKEN = HERE / "reports" / "video" / "voice" / "durations.json"
if _SPOKEN.exists():
    _seconds = json.loads(_SPOKEN.read_text())
    if set(_seconds) == set(SCRIPT):
        WEIGHT = {n: [w / sum(ws) * _seconds[n] for w in ws] for n, ws in WEIGHT.items()}
        SECONDS = sum(_seconds.values())
TOTAL = sum(map(sum, WEIGHT.values()))


def seconds_for(name, i):
    return WEIGHT[name][i] / TOTAL * SECONDS


# ---- what the program sees
def subtraction(s):
    """Frame 5, and frame 1 moved and blurred to match it as well as possible, on one grey scale."""
    q, best = low_pass(s, 0.36), None
    shift = s.stage_px[0] - s.stage_px[4]
    m, n = margin(shift, 6), q.frames.shape[-1]
    cut = np.s_[m : n - m, m : n - m]
    target = q.frames[4][cut] - q.frames[4][cut].mean()
    for angle in np.arange(12) * np.pi / 12:
        along = np.array([np.cos(angle), np.sin(angle)])
        made = np.stack([move(q.frames[0], *(shift + t * along))[cut].ravel() for t in range(-5, 6)], 1)
        made -= made.mean(0)
        gram = made.T @ made + np.eye(11) * q.noise * len(made)
        match = (made @ np.linalg.solve(gram, made.T @ target.ravel())).reshape(target.shape)
        if best is None or (target - match).var() < best[0]:
            best = (target - match).var(), match
    return [image / target.std() for image in (target, best[1])]


def shift_outside_log(s):
    """How far each frame sits from where the stage log puts it, nm, along the direction of the drift."""
    reach, found = 36, [np.zeros(2)]
    for k in range(1, 5):
        c = correlation_map(s.frames[0], s.frames[k], s.stage_px[0] - s.stage_px[k], reach)
        row, col = np.unravel_index(c.argmax(), c.shape)
        found.append(np.array([col - reach, row - reach]) * s.pixel_nm)
    return np.array(found) @ (found[-1] / np.hypot(*found[-1]))


def fringe_change(s):
    """Of the strongest sets of stripes, the one that blur explains worst: the frame of the jump, the share of its
    contrast that remains, the share that the best-fitting blur would leave, and a function that shows only this set."""
    cfg = CONFIG["lattice"]
    power, fx, fy, _ = fringe_strengths(s, cfg)
    found = fringe_step(s, cfg)
    onset, logs = found["onset"], np.log2(power)
    measured = logs[onset:].mean(0) - logs[:onset].mean(0)
    blur = np.log2(np.maximum(smear_response(fx, fy, cfg, found["smear_angle"]), 0.03))
    options = blur[None] - blur[:, None]
    closest = options.reshape(-1, len(fx))[((options - measured) ** 2).sum(-1).argmin()]
    worst = np.abs(measured - closest)[:4].argmax()  # among the four strongest sets

    def only(frame):
        f = np.fft.fftfreq(len(frame))
        keep = sum(
            np.exp(-((f[None] - g * fx[worst]) ** 2 + (f[:, None] - g * fy[worst]) ** 2) / 2 / 0.012**2)
            for g in (-1, 1)
        )
        return np.fft.ifft2(np.fft.fft2(frame - frame.mean()) * keep).real

    return onset, 2 ** (measured[worst] / 2), 2 ** (closest[worst] / 2), only  # contrast is the root of the power


PARTS = {cause: subtraction(SERIES[cause]) for cause in ("sample", "beam")}


# ---- small building blocks
def words(text, size=28, color=INK, weight="NORMAL", at=ORIGIN, edge=None):
    """Centred lines of text, drawn large and scaled down for even spacing. edge=LEFT puts the left end at `at`."""
    drawn = 96 if len(text) < 40 else 48  # Manim breaks long lines that are drawn very large
    label = VGroup()
    for n, row in enumerate(text.split("\n")):
        line = Text(row, font=FONT, font_size=drawn, color=color, weight=weight).scale(size / drawn)
        label.add(line.move_to(0.0155 * size * n * DOWN))
    label.move_to(at)
    return label if edge is None else label.next_to(at, -edge, buff=0)


def balanced(sentence):
    """Break a caption into lines of about equal length."""
    rows = int(np.ceil(len(sentence) / 84))
    return "\n".join(textwrap.wrap(sentence, int(len(sentence) / rows) + 6))


def at(x, y):
    return np.array([x, y, 0.0])


def pixels(image, limits):
    low, high = limits
    grey = (255 * np.clip((image - low) / (high - low), 0, 1)).astype(np.uint8)
    return np.dstack([grey, grey, grey, np.full(grey.shape, 255, np.uint8)])


def usual(s):
    return np.percentile(s.frames, [1, 99])


def picture(image, limits, size, where):
    shown = ImageMobject(pixels(image, limits))
    shown.set_resampling_algorithm(Pillow.Resampling.BICUBIC)
    shown.height = size
    return shown.move_to(where)


def border(size, where, color=PALE, width=2):
    return Square(size, color=color, stroke_width=width).move_to(where)


def movie(s, size, where, frames=range(5), each=0.55, limits=None, follow=None, loops=None, hold=0.0):
    """The recording, played in a loop. follow: a square (centre in pixels, size) that stays on the specimen.

    loops: play this many full loops, then hold the last frame. hold: seconds on frame 1 before playing, so that
    the blue square does not lag while the picture fades in."""
    frames = list(frames)
    reel = [pixels(s.frames[k], usual(s) if limits is None else limits) for k in frames]
    shown = picture(s.frames[frames[0]], usual(s) if limits is None else limits, size, where)
    shown.clock = -hold
    scale = size / s.frames.shape[-1]
    mark = VGroup()
    if follow:
        mark = Square(follow[1] * scale, color=BLUE, stroke_width=7)

    def place(k):
        x, y = np.array(follow[0]) - (s.stage_px[k] - s.stage_px[0]) - s.frames.shape[-1] / 2
        mark.move_to(where + at(x * scale, -y * scale))

    def play(mob, dt):
        mob.clock += dt
        shown_so_far = max(0, int(mob.clock // each))
        done = loops is not None and shown_so_far >= loops * len(frames)
        n = len(frames) - 1 if done else shown_so_far % len(frames)
        mob.pixel_array = reel[n]
        if follow:
            place(frames[n])

    if follow:
        place(frames[0])
    shown.add_updater(play)
    return shown, mark


def chip(cause, where, size=26):
    edge = RoundedRectangle(corner_radius=0.1, width=4.1, height=0.6, color=COLOR[cause], stroke_width=5)
    return VGroup(edge, words(SEEN[cause], size, weight="BOLD")).move_to(where)


def tick(size, where):
    box = RoundedRectangle(corner_radius=size / 6, width=size, height=size, stroke_width=0)
    box.set_fill(GREEN, 1).move_to(where)
    mark = VMobject(color="#ffffff", stroke_width=13 * size)
    corners = ((-0.25, 0), (-0.07, -0.2), (0.28, 0.22))
    return VGroup(box, mark.set_points_as_corners([where + at(a, b) * size for a, b in corners]))


def dots(corner, right, count, color, across=12, gap=0.25, radius=0.09):
    """One dot per recording. Returns all dots in grey, and the right answers in colour, row by row."""
    spot = lambda n: corner + at(gap * (n % across), -gap * (n // across))
    grey = VGroup(*[Dot(spot(n), radius, color=EMPTY) for n in range(count)])
    rows = [
        VGroup(*[Dot(spot(n), radius, color=color) for n in range(start, min(start + across, right))])
        for start in range(0, right, across)
    ]
    return grey, rows


def rise(bar):
    """A bar that grows upwards from its base, keeping its width."""
    height = bar.height
    bar.stretch(0.001, 1, about_edge=DOWN)
    return bar.animate.stretch_to_fit_height(height, about_edge=DOWN)


def greyed(mob, share=0.3):
    """An animation that fades lines and fills to a share of their strength, keeping empty fills empty."""
    mob.generate_target()
    for part in mob.target.family_members_with_points():
        part.set_stroke(opacity=part.get_stroke_opacity() * share)
        part.set_fill(opacity=part.get_fill_opacity() * share)
    return MoveToTarget(mob)


class Narrated(Scene):
    """A scene whose sentences set the clock. `spoken(i, ...)` shows sentence i and fills its time."""

    def setup(self):
        self.camera.background_color = BACK
        act, self.lines = SCRIPT[type(self).__name__]
        self.caption = VGroup()
        if act is not None:
            for n, name in enumerate(ACTS):
                here = n == act
                self.add(
                    words(
                        f"{n + 1}  {name}",
                        18,
                        INK if here else PALE,
                        "BOLD" if here else "NORMAL",
                        at(-6.6 + 3.5 * n, 3.72),
                        LEFT,
                    )
                )

    def title(self, text):
        self.add(words(text, 38, weight="BOLD", at=at(0, 3.0)))

    def spoken(self, i, *steps):
        """steps: (seconds, animations...) played in order; whatever is left of the sentence is a pause."""
        if SUBTITLES:
            self.remove(self.caption)
            self.caption = words(balanced(self.lines[i]), 22, SOFT, at=at(0, -3.6))
            self.add(self.caption)
        left = seconds_for(type(self).__name__, i)
        # every plain fade-in takes FADE seconds, as fast as the frames in the data scene
        steps = [(FADE if all(type(a) is FadeIn for a in rest) else seconds, *rest) for seconds, *rest in steps]
        pace = min(1, (left - 0.1) / max(sum(step[0] for step in steps), 0.1))
        for seconds, *animations in steps:
            self.play(*animations, run_time=seconds * pace)
            left -= seconds * pace
        self.wait(left)


def team_logo():
    """The Team One logo, top right, as on the team's other slides (its background made pure black)."""
    logo = ImageMobject(str(Path(__file__).parent / "team-one-logo.png")).scale_to_fit_height(1.0)
    return logo.move_to(at(6.45, 3.35))


# ---- 1  task definition
class Question(Narrated):
    def construct(self):
        self.add(team_logo())
        where = at(-3.3, -0.1)
        film, _ = movie(SERIES["beam"], 5.6, where)
        self.add(film, border(5.6, where), words("simulated microscope images", 18, SOFT, at=at(-3.3, -3.1)))
        self.spoken(0, (0.8, FadeIn(words("The image changes.", 44, weight="BOLD", at=at(3.4, 0.8)))))
        self.spoken(1, (0.6, FadeIn(words("A discovery,\nor an error?", 44, weight="BOLD", at=at(3.4, -0.5)))))


class Goal(Narrated):
    def construct(self):
        self.title("What could have changed?")
        self.spoken(0)
        shown = []
        for n, cause in enumerate(SEEN):
            where = at(-4.6 + 4.6 * n, -0.1)
            follow = ((57, 57), 34) if cause == "sample" else None
            # the same speed for all three: two full loops fit in the shortest sentence, after the fade-in
            each = (min(seconds_for("Goal", k + 1) for k in range(len(SEEN))) - 1.3) / 10
            film, mark = movie(SERIES[cause], 3.4, where, each=each, follow=follow, loops=2, hold=0.6)
            group = [chip(cause, at(where[0], 2.2)), border(3.4, where), mark]
            dim = []
            for old_film, old_group in shown[-1:]:  # the previous answer stops and turns grey
                old_film.clear_updaters()
                dim += [old_film.animate.set_opacity(0.3), *map(greyed, old_group)]
            self.spoken(n + 1, (0.6, *dim, FadeIn(film), *map(FadeIn, group)))
            shown.append((film, group))


# ---- 2  data
class Given(Narrated):
    def construct(self):
        s, xs = SERIES["beam"], np.linspace(-6.15, -1.25, 5)
        self.add(words("90 simulated recordings", 34, weight="BOLD", at=at(-3.7, 3.0)))
        frames = [picture(s.frames[k], usual(s), 1.15, at(x, 0.9)) for k, x in enumerate(xs)]
        self.spoken(
            0,
            (1.8, LaggedStart(*map(FadeIn, frames), lag_ratio=0.6)),
            (0.3, FadeIn(words("5 frames, 2 seconds apart", 22, SOFT, at=at(-3.7, -0.05)))),
        )
        spot = lambda n: at(1.6 + 0.33 * (n % 15), 2.35 - 0.36 * (n // 15) - (0 if n < 30 else 0.85))
        tiles = [Square(0.26, color=GREEN if n < 30 else PALE, stroke_width=2).move_to(spot(n)) for n in range(90)]
        for tile in tiles[:30]:
            tile.set_fill(GREEN, 1)
        known, test = VGroup(*tiles[:30]), VGroup(*tiles[30:])
        self.spoken(
            1,
            (
                1.0,
                FadeIn(words("30 with the correct answer", 25, weight="BOLD", at=at(3.9, 3.0))),
                LaggedStart(*map(FadeIn, known), lag_ratio=0.05),
            ),
            (
                1.0,
                FadeIn(words("60 without: to answer", 25, weight="BOLD", at=at(3.9, 1.35))),
                LaggedStart(*map(FadeIn, test), lag_ratio=0.03),
            ),
        )
        panel = RoundedRectangle(corner_radius=0.12, width=5.0, height=1.1, color=PALE, stroke_width=2)
        panel.set_fill(PANEL, 1).move_to(at(3.9, -1.9))
        self.spoken(2, (0.6, FadeIn(VGroup(panel, words("and your baseline program\nto beat", 22, at=at(3.9, -1.9))))))


# ---- 3  what we did
class Split(Narrated):
    def construct(self):
        self.title("How we used the data")
        parts = (
            ("Tuning", "600 simulated\n+ 30 labelled", GREEN, "5×CV:\n5 models"),
            ("Validation", "120 simulated\nrecordings", BLUE, "for optimizing the method;\nvote of the 5×CV models"),
            ("Testing", "30 labelled\nrecordings", BLUE, "the same 30,\nout of fold (5×CV)"),
            ("Submission", "60 unlabelled\nrecordings", GREY, "blinded test;\nvote of the 5×CV models"),
        )
        boxes = []
        for n, (name, what, color, note) in enumerate(parts):
            x = -5.1 + 3.4 * n
            box = RoundedRectangle(corner_radius=0.15, width=3.15, height=3.1, color=color, stroke_width=5)
            boxes.append(
                VGroup(
                    box.move_to(at(x, 0.45)),
                    words(name, 28, weight="BOLD", at=at(x, 1.5)),
                    words(what, 21, at=at(x, 0.55)),
                    words(note, 17, SOFT, at=at(x, -0.5)),
                )
            )
        source = words(
            "Data and simulator: TEM-view, by Roberto dos Reis, at the version pinned by the challenge.",
            19,
            SOFT,
            at=at(0, -1.9),
        )
        self.spoken(0, (0.5, FadeIn(boxes[0])), (0.5, FadeIn(source)))
        self.spoken(1, (0.5, FadeIn(boxes[1])), (0.5, FadeIn(boxes[2])), (0.5, FadeIn(boxes[3])))


class Compare(Narrated):
    def construct(self):
        self.title("Difference between frames")
        size, limits = 2.35, (-2.2, 2.2)
        xs = (-5.0, -1.9, 1.2)
        rows = (("sample", 0.95, "Match", "only noise is left"), ("beam", -1.7, "No match", "the sample changed"))
        heads = [
            words(text, 18, SOFT, at=at(x, 2.3)) for x, text in zip(xs, ("frame 1, shifted", "frame 5", "difference"))
        ]
        slide, compare, result = [], [], []
        for cause, y, verdict, why in rows:
            later, moved = PARTS[cause]
            first = picture(moved, limits, size, at(xs[0], y))
            slide += [FadeIn(first), FadeIn(border(size, at(xs[0], y)))]
            compare += [
                FadeIn(picture(later, limits, size, at(xs[1], y))),
                FadeIn(border(size, at(xs[1], y))),
                FadeIn(words("−", 46, weight="BOLD", at=at((xs[0] + xs[1]) / 2, y))),
            ]
            result += [
                FadeIn(words("=", 46, weight="BOLD", at=at((xs[1] + xs[2]) / 2, y))),
                FadeIn(picture(later - moved, limits, size, at(xs[2], y))),
                FadeIn(border(size, at(xs[2], y))),
                FadeIn(words(verdict, 34, weight="BOLD", at=at(2.75, y + 0.25), edge=LEFT)),
                FadeIn(words(why, 20, at=at(2.75, y - 0.35), edge=LEFT)),
            ]
        self.spoken(0, (0.9, FadeIn(heads[0]), *slide), (0.6, FadeIn(heads[1]), *compare))
        self.spoken(1, (0.8, FadeIn(heads[2]), *result))


class Measure(Narrated):
    """One frame turned into another by one transformation built from named parts, then compared."""

    def construct(self):
        self.title("Mimic the microscope, then compare")
        moved, after, target, first_last = CORRECTED
        limits = np.percentile(np.stack([moved, target]), [1, 99])
        size, y = 2.3, 0.1
        xs = (-4.6, 0.0, 4.6)
        frames = [picture(f, limits, size, at(x, y)) for f, x in zip((moved, after, target), xs)]
        names = VGroup(*[words(n, 18, SOFT, at=at(x, y + size / 2 + 0.3))
                         for n, x in zip(("frame 1", "frame 1, distorted like frame 5", "frame 5"), xs)])
        arrow = Arrow(at(xs[0] + 1.3, y), at(xs[1] - 1.3, y), buff=0, color=PALE, stroke_width=4)
        parts = words("distortions the microscope can cause: shift + blur + astigmatism + smear + contrast", 16, SOFT,
                      at=at(-2.3, y - 1.55))
        compare = words("≈ ?", 34, INK, at=at(2.3, y))
        result = VGroup(
            RoundedRectangle(corner_radius=0.08, width=size + 0.2, height=size + 0.2, color=GREEN, stroke_width=4)
            .move_to(at(xs[1], y)),
            RoundedRectangle(corner_radius=0.08, width=size + 0.2, height=size + 0.2, color=GREEN, stroke_width=4)
            .move_to(at(xs[2], y)),
            words(f"similarity {first_last:.2f}", 24, weight="BOLD", color=GREEN, at=at(2.3, -2.25)),
        )
        self.add(words(f"{SEEN['sample']}, {EXAMPLES['sample']}", 18, COLOR["sample"], at=at(0, 2.45)))
        self.spoken(
            0,
            (0.5, FadeIn(names[0]), FadeIn(frames[0]), FadeIn(names[2]), FadeIn(frames[2])),
            (1.2, GrowArrow(arrow), FadeIn(parts), FadeIn(names[1]), FadeIn(frames[1])),
        )
        self.spoken(1, (0.6, FadeIn(compare), FadeIn(result)))


def lightning(where, size=0.55):
    """A red lightning bolt: something happened here."""
    p = [(0.1, 0.5), (-0.25, -0.02), (0.0, -0.02), (-0.12, -0.5), (0.25, 0.08), (0.0, 0.08)]
    return Polygon(
        *[where + at(x * size, y * size) for x, y in p],
        color=WRONG_C,
        fill_color=WRONG_C,
        fill_opacity=1,
        stroke_width=1,
    )


class Patterns(Narrated):
    """The similarity of every pair of frames, as measured (1 - share that the pair's transformation cannot explain)."""

    def construct(self):
        self.title("Similarity of every pair of frames")
        reading = {"sample": "all similar", "instrument": "a sudden change", "beam": "fading with time"}
        cell = 0.62
        for n, (cause, text) in enumerate(reading.items()):
            middle = -4.55 + 4.55 * n
            sim = np.ones((5, 5))
            for (i, j), v in zip(combinations(range(5), 2), similarity(EVIDENCE[EXAMPLES[cause]]["free"])):
                sim[i, j] = sim[j, i] = v
            corner = at(middle - 2 * cell, 1.35)
            cells, labels = [], []
            for i in range(5):
                labels.append(words(str(i + 1), 15, SOFT, at=corner + at(i * cell, 0.45)))
                labels.append(words(str(i + 1), 15, SOFT, at=corner + at(-0.45, -i * cell)))
                row = VGroup()
                for j in range(5):
                    # a steeper scale than linear, so blocks and fades stand out: halfway between the plain
                    # scale (0.2 to 1) and a steep one (0.45 to 0.95, nearly dark below)
                    plain = float(np.clip((sim[i, j] - 0.2) / 0.8, 0, 1))
                    steep = 0.08 + 0.92 * float(np.clip((sim[i, j] - 0.45) / 0.5, 0, 1)) ** 1.5
                    strength = (plain + steep) / 2
                    where = corner + at(j * cell, -i * cell)
                    row.add(
                        Square(cell - 0.04, stroke_width=0, fill_color=COLOR[cause], fill_opacity=strength).move_to(
                            where
                        ),
                        words(f"{sim[i, j]:.2f}"[1:] if sim[i, j] < 1 else "1", 13, INK, at=where),
                    )
                cells.append(row)
            self.spoken(
                n,
                (0.4, *map(FadeIn, labels)),
                (1.2, LaggedStart(*map(FadeIn, cells), lag_ratio=0.4)),
                (
                    0.4,
                    FadeIn(words(text, 27, weight="BOLD", at=at(middle, 2.45))),
                    FadeIn(chip(cause, at(middle, -2.35))),
                    *([FadeIn(lightning(corner + at(2.5 * cell, 0.5)))] if cause == "instrument" else []),
                    FadeIn(words(f"{EXAMPLES[cause]}", 15, SOFT, at=at(middle, -2.85))),
                ),
            )
        self.add(words("frame × frame · 1 = same", 17, SOFT, at=at(0, -1.75)))


class Two(Narrated):
    """One real sample (labelled), read by both programs: ours stays high, the baseline drifts down."""

    def plot(self, values, x, color, label):
        width, height, y0 = 3.6, 2.0, -2.1
        x0 = x - width / 2
        axes = VGroup(
            Line(at(x0, y0), at(x0 + width, y0), color=PALE, stroke_width=2),
            Line(at(x0, y0), at(x0, y0 + height), color=PALE, stroke_width=2),
            words("1", 15, SOFT, at=at(x0 - 0.2, y0 + height)),
            words("0", 15, SOFT, at=at(x0 - 0.2, y0)),
            words(label, 18, SOFT, at=at(x, y0 + height + 0.3)),
            *[words(str(k + 1), 15, SOFT, at=at(x0 + width * k / 4, y0 - 0.25)) for k in range(5)],
        )
        spots = [at(x0 + width * k / 4, y0 + height * min(max(v, 0), 1.05)) for k, v in enumerate(values)]
        dots = [Dot(p, 0.08, color=color) for p in spots]
        lines = [Line(a, b, color=color, stroke_width=4) for a, b in zip(spots, spots[1:])]
        return axes, dots, lines

    def construct(self):
        self.title("One real sample, two programs")
        name = EXAMPLES["sample"]
        s = SERIES["sample"]
        x0, gap, y = -2.4, 1.2, 1.55
        final = [at(x0 + gap * k, y) for k in range(5)]
        drift = (s.stage_px - s.stage_px[0]) * 0.03
        thumbs = [picture(s.frames[k], usual(s), 1.0, final[k] + at(-drift[k][0], drift[k][1])) for k in range(5)]
        both = words("both: undo the logged stage move", 20, SOFT, at=at(0, 0.75))
        self.spoken(
            0,
            (0.6, LaggedStart(*map(FadeIn, thumbs), lag_ratio=0.3)),
            (0.8, *[thumb.animate.move_to(p) for thumb, p in zip(thumbs, final)], FadeIn(both)),
        )
        ours = similarity(EVIDENCE[name]["smear"][:4])
        mine = self.plot([1.0, *ours], -3.4, BLUE, "our program: allowing blur and focus")
        theirs = self.plot(baseline_similarity(name), 3.4, "#9a9a9a", "baseline: plain similarity")
        for i, ((axes, dots, lines), verdict, ok) in enumerate(
            (
                (mine, ENSEMBLE.decide(EVIDENCE[name], CASES[name])["origin"], True),
                (theirs, VALIDATION["cases"][name]["baseline"], VALIDATION["cases"][name]["baseline"] == "sample"),
            )
        ):
            x = -3.4 if i == 0 else 3.4
            answer = words(
                f"{SEEN[verdict]}  {'✓' if ok else '✗'}", 22, RIGHT_C if ok else WRONG_C, "BOLD", at=at(x, -2.75)
            )
            self.spoken(
                i + 1,
                (0.4, FadeIn(axes)),
                (1.2, LaggedStart(*[FadeIn(d) for d in dots], *[Create(ln) for ln in lines], lag_ratio=0.25)),
                (0.4, FadeIn(answer)),
            )


class Rules(Narrated):
    """The decision list as one picture: each question, what it looks for, and the answer on a yes."""

    def construct(self):
        self.title("How it decides")
        rows = (
            ("a pixel or column stays put as the sample moves", "defect", "instrument", "1"),
            ("in a crystal, one lattice pattern suddenly fades", "fringe", "instrument", "2"),
            ("the lattice moved more than the stage log says", "drift", "instrument", "3"),
            ("the image moved more than the stage log says", "drift", "instrument", "4"),
            ("similarity drops once, at some frame", "step", "instrument", "5"),
            ("similarity keeps falling", "ramp", "beam", "6"),
            ("none of these", "flat", "sample", ""),
        )
        steps = []
        for n, (question, icon, cause, threshold) in enumerate(rows):
            y = 2.3 - 0.64 * n
            picture_ = self.icon(icon, at(-5.4, y))
            row = VGroup(
                words(f"{n + 1}" if threshold else "", 22, SOFT, at=at(-6.4, y)),
                picture_,
                words(question, 20, at=at(-4.6, y), edge=LEFT),
                words(f"> t{threshold}  yes →" if threshold else "→", 19, SOFT, at=at(2.85, y)),
                small_chip(cause, at(4.5, y)),
            )
            if n < len(rows) - 1:
                row.add(words("no ↓", 14, SOFT, at=at(-6.4, y - 0.33)))
            steps.append((0.35, FadeIn(row)))
        self.spoken(0, *steps)
        # tuning, as a picture: how many of the 600 synthetic recordings come out right as threshold t5 is varied
        # written by scripts/reproduce.py from the same model and data; every 4th point is enough for the picture
        with open(RESULTS / "reproduced" / "tuning_curve_beam_change.csv") as f:
            curve = [(float(r["factor"]), int(r["correct"])) for r in csv.DictReader(f)][::4]
        x0, y0, w, h = -5.6, -2.95, 3.2, 0.75
        low, high = min(c for _, c in curve), max(c for _, c in curve)
        spots = [at(x0 + w * (np.log2(f) + 2) / 4, y0 + h * (c - low) / (high - low)) for f, c in curve]
        best = spots[int(np.argmax([c for _, c in curve]))]
        tuned = VGroup(
            words("tuning", 18, weight="BOLD", at=at(-6.6, -2.2), edge=LEFT),
            Line(at(x0, y0), at(x0 + w, y0), color=PALE, stroke_width=2),
            VMobject(color=BLUE, stroke_width=4).set_points_as_corners(spots),
            Dot(best, 0.09, color=GREEN),
            words(f"best t6: {high} of {SEEN_BY_FIRST} right", 15, GREEN, at=best + at(0.15, 0.25), edge=LEFT),
            words("¼×", 14, SOFT, at=at(x0, y0 - 0.22)),
            words("t6 (beam)", 14, SOFT, at=at(x0 + w / 2, y0 - 0.22)),
            words("4×", 14, SOFT, at=at(x0 + w, y0 - 0.22)),
        )
        # not sure, as a picture: a band of ±30 % around the threshold
        cx, cy = 2.0, -2.6
        unsure = VGroup(
            words("not sure", 18, weight="BOLD", color=ORANGE, at=at(cx - 1.9, -2.2), edge=LEFT),
            Line(at(cx - 1.9, cy), at(cx + 1.9, cy), color=PALE, stroke_width=2),
            Rectangle(width=1.1, height=0.3, stroke_width=0, fill_color=ORANGE, fill_opacity=0.45).move_to(at(cx, cy)),
            Line(at(cx, cy - 0.25), at(cx, cy + 0.25), color=INK, stroke_width=3),
            words("t", 16, at=at(cx, cy - 0.42)),
            words("no", 15, SOFT, at=at(cx - 1.4, cy - 0.35)),
            words("yes", 15, SOFT, at=at(cx + 1.4, cy - 0.35)),
            words("÷1.3 to ×1.3", 14, ORANGE, at=at(cx, cy + 0.35)),
        )
        self.spoken(1, (0.6, FadeIn(tuned)))
        self.spoken(2, (0.5, FadeIn(unsure)))

    @staticmethod
    def icon(kind, where):
        box = Square(0.62, color=PALE, stroke_width=2).move_to(where)
        if kind == "defect":
            return VGroup(
                box,
                Dot(where + at(-0.12, 0.1), 0.045, color=INK),
                Line(where + at(0.15, -0.3), where + at(0.15, 0.3), color=INK, stroke_width=3),
            )
        if kind == "fringe":
            lines = VGroup(
                *[
                    Line(where + at(-0.25, d), where + at(0.25, d + 0.2), color=INK if i < 2 else PALE, stroke_width=3)
                    for i, d in enumerate((-0.2, -0.05, 0.1))
                ]
            )
            return VGroup(box, lines)
        if kind == "drift":
            return VGroup(
                Square(0.45, color=INK, stroke_width=2).move_to(where + at(-0.08, 0.08)),
                Square(0.45, color=ORANGE, stroke_width=2).move_to(where + at(0.1, -0.1)),
            )
        values = {"step": [0.9, 0.9, 0.2, 0.2, 0.2], "ramp": [1, 0.75, 0.5, 0.25, 0.05], "flat": [0.9] * 5}[kind]
        spots = [where + at(-0.3 + 0.15 * k, -0.28 + 0.56 * v) for k, v in enumerate(values)]
        return VGroup(box, VMobject(color=BLUE, stroke_width=4).set_points_as_corners(spots))


class Extras(Narrated):
    def construct(self):
        self.title("What the similarity misses")
        size, y = 2.9, 0.35
        texts = (
            ("Detector defect", "The sample moves,\nthe white line does not."),
            ("Hidden drift (image or lattice)", "The image moves,\nthe log says it does not."),
            ("Focus jump in a crystal", "One set of stripes\nsuddenly fades."),
        )
        found = [FLAGGED[name] for name in (("defect",), ("fringe_offset", "drift"), ("fringe_step",))]
        heads = [
            VGroup(
                words(name, 25, weight="BOLD", at=at(x, 2.2)),
                words(text, 21, at=at(x, -1.75)),
                words(f"decided {sum(n)} of our 90 answers", 21, ORANGE, "BOLD", at=at(x, -2.6)),
            )
            for x, (name, text), n in zip((-4.6, 0, 4.6), texts, found)
        ]
        where = at(-4.6, y)
        film, _ = movie(DEFECT, size, where, (3, 4), 0.5, np.percentile(DEFECT.frames[:3], [1, 99.8]))
        line = Rectangle(width=0.3, height=size, color=ORANGE, stroke_width=5).move_to(
            where + at((94 / 112 - 0.5) * size, 0)
        )
        away = shift_outside_log(DRIFT)
        spots = [at(-1.3 + 0.6 * k, y - 1.2 + 1.2 * v) for k, v in enumerate(away)]
        image = VMobject(color=ORANGE, stroke_width=6).set_points_as_corners(spots)
        log = Line(spots[0], at(1.1, y - 1.2), color=SOFT, stroke_width=5)
        names = VGroup(
            words("image", 19, at=spots[-1] + at(0.15, 0), edge=LEFT), words("log", 19, at=at(1.25, y - 1.2), edge=LEFT)
        )
        onset, _, _, only = fringe_change(CRYSTAL)
        before, after = (only(CRYSTAL.frames[k])[30:74, 4:48] for k in (onset - 1, onset))
        top = np.abs(before).max()
        strong, faint = (picture(x, (-top, top), size, at(4.6, y)) for x in (before, after))
        self.spoken(
            0,
            (1.2, FadeIn(heads[0]), FadeIn(film), FadeIn(border(size, where)), FadeIn(line)),
            (1.4, FadeIn(heads[1]), Create(image), Create(log)),
            (0.2, FadeIn(names)),
            (0.5, FadeIn(heads[2]), FadeIn(strong), FadeIn(border(size, at(4.6, y)))),
            (0.8, FadeIn(faint)),
        )


class Answer(Narrated):
    def construct(self):
        self.title("Output")
        simple = {
            "nothing left to explain": "no change found",
            "focus or astigmatism step": "sudden focus jump",
            "gradual change of the specimen": "grows steadily",
        }
        steps = [[], [], [], []]
        for n, (cause, name) in enumerate(EXAMPLES.items()):
            v, x = VERDICTS[name], -4.6 + 4.6 * n
            assert v["origin"] == cause
            card = RoundedRectangle(corner_radius=0.12, width=4.35, height=5.55, color=PALE, stroke_width=2)
            film, _ = movie(SERIES[cause], 2.3, at(x, 1.15))
            self.add(card.move_to(at(x, -0.27)), film, border(2.3, at(x, 1.15)))
            rows = (
                ("prediction", SEEN[cause]),
                ("why", simple[v["kind"]]),
                ("first occurred", f"frame {int(v['onset']) + 1}" if v["onset"] else "–"),
                ("sure?", "yes" if v["sure"] == "sure" else "not sure"),
            )
            for r, (what, value) in enumerate(rows):
                y = -0.5 - 0.6 * r
                steps[r].append(
                    FadeIn(
                        VGroup(
                            words(what, 16, SOFT, at=at(x - 2.0, y), edge=LEFT),
                            words(value, 19, weight="BOLD", at=at(x - 0.78, y), edge=LEFT),
                        )
                    )
                )
        self.spoken(0, (0.9, *steps[0]), (0.9, *steps[1]), (0.9, *steps[2]))
        self.spoken(1, (0.6, *steps[3]))


# ---- 4  the result
def marker(kind, where, radius=0.09):
    """right or wrong (green or red); sure is a filled dot, not sure an open ring."""
    color = RIGHT_C if kind[0] == "r" else WRONG_C
    if kind[1] == "s":
        return Dot(where, radius, color=color)
    return Circle(radius * 0.85, color=color, stroke_width=3.5).move_to(where)


def comparison(ours_rows, theirs_rows, pitch, radius, ours_corner, theirs_corner, row_names=()):
    """Our grid and the baseline's, always built in the same order: both headings, our dots, our count and the
    legend is on screen from the start), the baseline's dots, its count, and then how sure each one is, both at once.
    ours_rows: rows of kinds ("rs", "rn", "wn", "ws"); theirs_rows: rows of True (correct) / False."""
    kinds = [k for row in ours_rows for k in row]
    total, right = len(kinds), sum(k[0] == "r" for k in kinds)
    base_right = sum(ok for row in theirs_rows for ok in row)
    spot = lambda corner, r, c: corner + at(pitch * c, -pitch * r)
    ours = [
        VGroup(*[marker(k, spot(ours_corner, r, c), radius) for c, k in enumerate(row)])
        for r, row in enumerate(ours_rows)
    ]
    theirs = [
        VGroup(*[Dot(spot(theirs_corner, r, c), radius, color=RIGHT_C if ok else WRONG_C) for c, ok in enumerate(row)])
        for r, row in enumerate(theirs_rows)
    ]
    names = [words(n, 15, SOFT, at=spot(ours_corner, r, 0) + at(-0.4, 0), edge=RIGHT) for r, n in enumerate(row_names)]
    return [
        (0.3, FadeIn(words("Our program", 22, at=at(-3.0, 2.15))), FadeIn(words("Baseline", 22, at=at(3.0, 2.15)))),
        (1.2, LaggedStart(*[FadeIn(VGroup(row, *names[r : r + 1])) for r, row in enumerate(ours)], lag_ratio=0.4)),
        (
            0.3,
            FadeIn(words(f"{right} of {total} correct", 38, weight="BOLD", at=at(-3.0, 1.25))),
        ),
        (1.2, LaggedStart(*map(FadeIn, theirs), lag_ratio=0.4)),
        (0.3, FadeIn(words(f"{base_right} of {total} correct", 38, weight="BOLD", at=at(3.0, 1.25)))),
        (
            0.3,
            FadeIn(words(confidence_line(kinds), 20, at=at(-3.0, -2.63))),
            FadeIn(words("Confidence: N/A", 20, at=at(3.0, -2.63))),
        ),
    ]


def by_model():
    """The 30 labelled recordings in 5 rows: row k holds the 6 that model k was tuned without. Correct on the left."""
    ours, theirs = [], []
    for k in range(len(ENSEMBLE.models)):
        mine = [v for name, v in VALIDATION["cases"].items() if ENSEMBLE.fold[name] == k]
        ours.append(kinds_of(mine))
        theirs.append(sorted((v["baseline"] == v["truth"] for v in mine), reverse=True))
    return ours, theirs


class Result(Narrated):
    def construct(self):
        self.title("Test set: your 30 labelled recordings, 5×CV")
        self.add(legend(-0.15))  # the key to the dots stays on screen the whole time
        ours, theirs = by_model()
        names = [f"model {k + 1}" for k in range(len(ours))]
        self.spoken(0, *comparison(ours, theirs, 0.42, 0.15, at(-4.05, 0.35), at(1.95, 0.35), names))
        self.spoken(1, (1.4, Wait(1.4)))


class Synthetic(Narrated):
    def construct(self):
        self.title("Synthetic validation set: vote of the 5×CV models")
        self.add(legend(-0.15))  # the key to the dots stays on screen the whole time
        ours = [SYN_KINDS[s : s + 12] for s in range(0, len(SYN_KINDS), 12)]
        flat = [i < SYN_BASE for i in range(len(SYN_KINDS))]
        theirs = [flat[s : s + 12] for s in range(0, len(flat), 12)]
        self.spoken(0, *comparison(ours, theirs, 0.25, 0.09, at(-4.375, 0.35), at(1.625, 0.35)))


class Submission(Narrated):
    def construct(self):
        self.title("Your 60 unlabelled recordings: our answers")
        steps = []
        for n, cause in enumerate(("sample", "instrument", "beam")):
            x = -4.6 + 4.6 * n
            chosen = sorted(v["sure"] != "sure" for v in TEST if v["origin"] == cause)
            marks = VGroup()
            for m, unsure in enumerate(chosen):
                where = at(x - 1.0 + 0.4 * (m % 6), 1.0 - 0.4 * (m // 6))
                if unsure:
                    marks.add(Circle(0.12, color=COLOR[cause], stroke_width=3.5).move_to(where))
                else:
                    marks.add(Dot(where, 0.14, color=COLOR[cause]))
            steps.append(
                (
                    0.5,
                    FadeIn(chip(cause, at(x, 2.0))),
                    FadeIn(marks),
                    FadeIn(words(f"{len(chosen)}", 40, weight="BOLD", at=at(x, -1.35))),
                )
            )
        self.add(
            Dot(at(-1.9, -2.2), 0.14, color=GREY),
            words("sure", 19, SOFT, at=at(-1.35, -2.2)),
            Circle(0.12, color=GREY, stroke_width=3.5).move_to(at(0.1, -2.2)),
            words("not sure", 19, SOFT, at=at(0.9, -2.2)),
        )
        self.add(team_logo())
        code = words("github.com/TEAM-ONE-AI/tem-sample-instrument-beam-classifier", 22, INK, at=at(0, -2.85))
        self.spoken(0, *steps, (0.5, FadeIn(code)))


class Frames(Narrated):
    def construct(self):
        self.title("With fewer frames")
        self.add(
            words(
                f"correct answers out of the {COUNT} test recordings; both programs get the same frames",
                20,
                SOFT,
                at=at(0, 2.4),
            )
        )
        floor, steps = -2.3, []
        self.add(Line(at(-5, floor), at(5, floor), color=PALE, stroke_width=2))
        for n, frames in enumerate((5, 4, 3)):
            group = [FadeIn(words(f"{frames} frames", 24, at=at(-3.3 + 3.3 * n, floor - 0.35)))]
            for key, name, color, side in (
                ("method", "our\nprogram", BLUE, -0.6),
                ("baseline", "baseline", "#6f6f6f", 0.6),
            ):
                value, x = FEWER[key][n], -3.3 + 3.3 * n + side
                bar = Rectangle(width=1.1, height=3.9 * value / COUNT, stroke_width=0, fill_opacity=1, fill_color=color)
                bar.move_to(at(x, floor), aligned_edge=DOWN)
                top = bar.get_top()
                group += [
                    rise(bar),
                    FadeIn(words(str(value), 28, weight="BOLD", at=top + at(0, 0.28))),
                    FadeIn(words(name, 17, "#ffffff", at=at(x, floor + 0.4))),
                ]
            steps.append((1.0, *group))
        self.spoken(0, *steps)


def confidence_line(kinds):
    count = {k: kinds.count(k) for k in ("rs", "ws")}
    return f"When sure, correct {100 * count['rs'] / (count['rs'] + count['ws']):.0f}% of the time"


def legend(top=0.15):
    """The four kinds of dot, stacked in the gap between the two grids."""
    group = VGroup()
    for n, (kind, text) in enumerate(
        (("rs", "correct, sure"), ("rn", "correct, not sure"), ("wn", "wrong, not sure"), ("ws", "wrong, sure"))
    ):
        y = top - 0.42 * n
        group.add(marker(kind, at(-0.8, y), 0.1), words(text, 18, SOFT, at=at(-0.55, y), edge=LEFT))
    return group


def small_chip(cause, where):
    short = {"sample": "real sample", "instrument": "instrument", "beam": "beam damage"}[cause]
    edge = RoundedRectangle(corner_radius=0.08, width=1.75, height=0.42, color=COLOR[cause], stroke_width=4)
    return VGroup(edge, words(short, 16, weight="BOLD")).move_to(where)


def mini_plot(values, where, color, width=1.4, height=0.9):
    """Frame 1 to frame 5 along the bottom, the measured value upwards."""
    x0, y0 = where[0] - width / 2, where[1] - height / 2
    axes = VGroup(
        Line(at(x0, y0), at(x0 + width, y0), color=PALE, stroke_width=2),
        Line(at(x0, y0), at(x0, y0 + height), color=PALE, stroke_width=2),
    )
    spots = [at(x0 + width * k / 4, y0 + height * v) for k, v in enumerate(values)]
    curve = VMobject(color=color, stroke_width=5).set_points_as_corners(spots)
    return VGroup(axes, curve, *[Dot(p, 0.05, color=color) for p in spots])


class Models(Narrated):
    def construct(self):
        self.title("Our program and the baseline")
        both = words("Both: first undo the stage move", 22, SOFT, at=at(0, 2.45))
        plots_y, chips_y = -1.35, -2.35
        causes = ("sample", "instrument", "beam")

        # ours, on the left: every pair of frames, then the change that no blur or focus explains
        cx = -3.55
        boxes = [Square(0.34, color=INK, stroke_width=2).move_to(at(cx - 1.1 + 0.55 * k, 0.75)) for k in range(5)]
        arcs = VGroup(
            *[
                ArcBetweenPoints(boxes[i].get_top(), boxes[j].get_top(), angle=-1.4, color=BLUE, stroke_width=2)
                for i in range(5)
                for j in range(i + 1, 5)
            ]
        )
        ours = VGroup(
            words("Our program", 28, weight="BOLD", color=BLUE, at=at(cx, 1.85)),
            *boxes,
            arcs,
            words("every pair of frames, allowing for blur and focus", 17, at=at(cx, 0.2)),
            words("similarity to frame 1, frame 1 to 5", 17, SOFT, at=at(cx, -0.6)),
        )
        for k, (cause, values) in enumerate(
            zip(causes, ([0.9] * 5, [0.9, 0.9, 0.15, 0.15, 0.15], [1, 0.75, 0.5, 0.25, 0]))
        ):
            ours.add(
                mini_plot(values, at(cx - 2.0 + 2.0 * k, plots_y), BLUE),
                small_chip(cause, at(cx - 2.0 + 2.0 * k, chips_y)),
            )

        # the baseline, on the right: three detector or drift signs, then the match with frame 1
        cx = 3.55
        hot = VGroup(Square(0.7, color=INK, stroke_width=2), Dot(ORIGIN, 0.06, color=INK)).move_to(at(cx - 2.0, 1.0))
        column = VGroup(
            Square(0.7, color=INK, stroke_width=2),
            Rectangle(width=0.1, height=0.7, stroke_width=0, fill_color=INK, fill_opacity=0.8).shift(at(0.12, 0)),
        ).move_to(at(cx, 1.0))
        shifted = VGroup(
            Square(0.6, color=INK, stroke_width=2),
            Square(0.6, color=ORANGE, stroke_width=2).shift(at(0.15, -0.1)),
        ).move_to(at(cx + 2.0, 1.0))
        theirs = VGroup(
            words("Baseline", 28, weight="BOLD", color="#9a9a9a", at=at(cx, 1.85)),
            hot,
            column,
            shifted,
            words("bright pixels", 16, at=at(cx - 2.0, 0.4)),
            words("brighter or\ndarker column", 16, at=at(cx, 0.3)),
            words("leftover shift", 16, at=at(cx + 2.0, 0.4)),
            words("any of these: instrument", 17, ORANGE, "BOLD", at=at(cx, -0.2)),
        )
        otherwise = words("otherwise: similarity to frame 1, frame 1 to 5", 17, SOFT, at=at(cx, -0.6))
        later = VGroup(otherwise)
        for k, (cause, values) in enumerate(
            zip(causes, ([0.9] * 5, [0.9, 0.9, 0.15, 0.15, 0.15], [1, 0.75, 0.5, 0.25, 0]))
        ):
            later.add(
                mini_plot(values, at(cx - 2.0 + 2.0 * k, plots_y), "#9a9a9a"),
                small_chip(cause, at(cx - 2.0 + 2.0 * k, chips_y)),
            )
        self.add(Line(at(0, 2.05), at(0, -2.65), color=EMPTY, stroke_width=2))
        self.spoken(0, (0.5, FadeIn(both)))
        self.spoken(1, (0.5, FadeIn(ours)))
        self.spoken(2, (0.5, FadeIn(theirs)))
        self.spoken(3, (0.5, FadeIn(later)))


class Score(Narrated):
    """The organisers' score (score_origin.py): macro-F1 x 100, averaged with the same on graphene and protein."""

    def construct(self):
        self.title("Score")
        floor = -1.35
        self.add(Line(at(-6.0, floor), at(6.0, floor), color=PALE, stroke_width=2))
        axis = VGroup(Line(at(-6.0, floor), at(-6.0, floor + 3.0), color=PALE, stroke_width=2))
        for v in (0, 50, 100):
            axis.add(
                Line(at(-6.1, floor + 0.03 * v), at(-6.0, floor + 0.03 * v), color=PALE, stroke_width=2),
                words(str(v), 15, SOFT, at=at(-6.35, floor + 0.03 * v)),
            )
        axis.add(words("macro-F1 × 100", 16, SOFT, at=at(-6.9, floor + 1.5)).rotate(np.pi / 2))
        self.add(axis)
        for n, (scores, name) in enumerate(
            (
                (CHALLENGE, "test set (30): challenge score\nall + graphene & frozen protein"),
                (SYN_SCORE, "synthetic validation set (120)\nmacro-F1, all recordings"),
            )
        ):
            middle, steps = -3.2 + 6.4 * n, []
            for k, (key, label, color) in enumerate(
                (
                    ("ours", "our\nprogram", BLUE),
                    ("baseline", "baseline", "#6f6f6f"),
                    ("sample", 'always\n"real sample"', EMPTY),
                )
            ):
                x = middle - 1.6 + 1.6 * k
                value = scores[key]
                bar = Rectangle(width=1.2, height=3.0 * value / 100, stroke_width=0, fill_opacity=1, fill_color=color)
                bar.move_to(at(x, floor), aligned_edge=DOWN)
                top = bar.get_top()
                steps.append(
                    (
                        0.5,
                        rise(bar),
                        FadeIn(words(f"{value:.1f}", 26, weight="BOLD", at=top + at(0, 0.3))),
                        FadeIn(words(label, 16, at=at(x, floor - 0.45))),
                    )
                )
            steps.append((0.3, FadeIn(words(name, 20, SOFT, at=at(middle, floor - 1.3)))))
            self.spoken(n, *steps)


class Onset(Narrated):
    """All 120 synthetic validation recordings cut to 3, 4 and 5 frames: correct answers, ours and the baseline's."""

    def construct(self):
        self.title("How many frames are needed?")
        floor, steps, total = -1.9, [], 120
        self.add(
            words("all 120 synthetic validation recordings", 19, SOFT, at=at(0, 2.45)),
            Line(at(-4.6, floor), at(4.6, floor), color=PALE, stroke_width=2),
        )
        for i, n in enumerate((3, 4, 5)):
            ours, sure, theirs = ALL_FRAMES[n]
            x = -3.0 + 3.0 * i
            solid = Rectangle(
                width=1.0, height=3.4 * sure / total, stroke_width=0, fill_color=RIGHT_C, fill_opacity=1
            ).move_to(at(x - 0.55, floor), aligned_edge=DOWN)
            light = Rectangle(
                width=1.0, height=3.4 * (ours - sure) / total, stroke_width=0, fill_color=RIGHT_C, fill_opacity=0.35
            ).next_to(solid, UP, buff=0)
            base = Rectangle(
                width=1.0, height=3.4 * theirs / total, stroke_width=0, fill_color="#6f6f6f", fill_opacity=1
            ).move_to(at(x + 0.55, floor), aligned_edge=DOWN)
            steps.append(
                (
                    0.6,
                    FadeIn(solid),
                    FadeIn(light),
                    FadeIn(words(str(ours), 24, weight="BOLD", at=at(x - 0.55, floor + 3.4 * ours / total + 0.3))),
                    FadeIn(base),
                    FadeIn(words(str(theirs), 24, SOFT, at=at(x + 0.55, floor + base.height + 0.3))),
                    FadeIn(words(f"{n} frames", 22, at=at(x, floor - 0.35))),
                )
            )
        self.add(
            words("correct answers, of 120", 18, SOFT, at=at(0, floor - 0.8)),
            Square(0.25, stroke_width=0, fill_color=RIGHT_C, fill_opacity=1).move_to(at(-6.1, 1.95)),
            words("our program, correct and sure", 16, at=at(-5.85, 1.95), edge=LEFT),
            Square(0.25, stroke_width=0, fill_color=RIGHT_C, fill_opacity=0.35).move_to(at(-6.1, 1.55)),
            words("our program, correct, not sure", 16, at=at(-5.85, 1.55), edge=LEFT),
            Square(0.25, stroke_width=0, fill_color="#6f6f6f", fill_opacity=1).move_to(at(-6.1, 1.15)),
            words("baseline, correct", 16, at=at(-5.85, 1.15), edge=LEFT),
        )
        self.spoken(0, *steps)


class Recap(Narrated):
    def construct(self):
        self.title("Task checklist")
        # all "sure" answers we can check: the 30 test recordings and the 120 synthetic validation recordings
        sure_all = len(SURE) + sum(k[1] == "s" for k in SYN_KINDS)
        sure_right = (len(SURE) - WRONG_SURE + SYN_KINDS.count("rs")) / sure_all
        unsure = [v for v in CHECKED if v["sure"] != "sure"]
        unsure_right = (sum(v["ours"] == v["truth"] for v in unsure) + SYN_KINDS.count("rn")) / (
            len(unsure) + sum(k[1] == "n" for k in SYN_KINDS))
        rows = (  # asked for, our program, the baseline (which gives only the cause)
            ("Correct answers", f"{OURS}/{COUNT} ({OURS / COUNT:.0%})", f"{BASE}/{COUNT} ({BASE / COUNT:.0%})"),
            ("Reason", "the rule that decided, with its values", "N/A"),
            ("Frame it first occurred", f"{ONSET_RIGHT} of {FAULTS_FOUND} right (simulated)", "N/A"),
            ("Correct: sure / not sure", f"{sure_right:.0%} / {unsure_right:.0%}", "N/A"),
            (
                "Frames needed",
                f"4 of 5 ({ALL_FRAMES[4][0]} vs {ALL_FRAMES[5][0]} of 120)",
                f"{ALL_FRAMES[3][2]}→{ALL_FRAMES[5][2]} of 120",
            ),
        )
        self.add(
            words("Our program", 26, SOFT, at=at(1.5, 2.15)),
            words("Baseline", 26, SOFT, at=at(5.3, 2.15)),
        )
        steps = []
        for n, (asked, ours, theirs) in enumerate(rows):
            y = 1.3 - 0.9 * n
            row = VGroup(
                tick(0.42, at(-6.0, y)),
                words(asked, 28, weight="BOLD", at=at(-5.5, y), edge=LEFT),
                words(ours, 26, weight="BOLD", at=at(1.5, y)),
                words(theirs, 26, SOFT if theirs == "N/A" else INK, at=at(5.3, y)),
            )
            steps.append((0.4, FadeIn(row)))
        assert seconds_for("Recap", 0) >= FADE * len(steps) + 1.0, "the last row would not stay a full second"
        self.spoken(0, *steps)


# ---- the whole film
def clock(seconds):
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def starts():
    lengths = [sum(seconds_for(name, i) for i in range(len(lines))) for name, (_, lines) in SCRIPT.items()]
    return np.cumsum([0, *lengths[:-1]])


def write_script():
    count = sum(len(x.split()) for _, lines in SCRIPT.values() for x in lines)
    page = [
        "# Video script",
        "",
        f"{count} spoken words, {clock(SECONDS)} at a calm pace. Written by `scripts/video/explainer.py`; "
        "change the text there. All scenes on one page: `reports/video/storyboard.png`.",
        "",
    ]
    last = -1
    for start, (name, (act, lines)) in zip(starts(), SCRIPT.items()):
        if act != last:
            page += ["## " + ("The end" if act is None else f"{act + 1}. {ACTS[act]}"), ""]
            last = act
        page += [f"**{clock(start)} {name}.** " + " ".join(lines), ""]
    (HERE / "reports" / "video" / "VIDEO_SCRIPT.md").write_text("\n".join(page))
    return count


def readme_stills(stills):
    """The stills without the guide bar at the top and the spoken line at the bottom, for the README."""
    folder = stills[0].parent / "readme"
    folder.mkdir(exist_ok=True)
    for still in stills:
        picture = Pillow.open(still)
        bright = (np.asarray(picture.convert("L")) > 40).any(axis=1)
        rows = np.flatnonzero(bright)
        bottom = rows[-1]
        if SUBTITLES:
            for row in rows[::-1]:  # walk up through the spoken line (one or two lines, small gaps)
                if bottom - row > 20:
                    break
                bottom = row
            bottom -= 10
        else:
            bottom = min(picture.height, bottom + 20)
        picture.crop((0, int(0.07 * picture.height), picture.width, bottom)).save(folder / still.name)


def storyboard(stills):
    """One page: the last picture of every scene, with its time and its spoken text."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = -(-len(SCRIPT) // 3)
    fig, axes = plt.subplots(
        rows, 3, figsize=(21, 6 * rows), facecolor=BACK, gridspec_kw=dict(hspace=0.42, wspace=0.06)
    )
    for ax, still, start, (act, lines) in zip(axes.flat, stills, starts(), SCRIPT.values()):
        ax.imshow(Pillow.open(still))
        ax.set(xticks=[], yticks=[])
        for side in ax.spines.values():
            side.set_color(PALE)
        name = "The end" if act is None else f"{act + 1}  {ACTS[act]}"
        ax.set_title(f"{clock(start)}   {name}", loc="left", fontsize=17, weight="bold", color=INK)
        ax.text(
            0,
            -0.04,
            "\n".join(textwrap.wrap(" ".join(lines), 47)),
            transform=ax.transAxes,
            va="top",
            fontsize=14,
            color=INK,
            linespacing=1.4,
        )
    for ax in axes.flat[len(SCRIPT) :]:
        ax.axis("off")
    fig.savefig(HERE / "reports" / "video" / "storyboard.png", dpi=110, bbox_inches="tight", facecolor=BACK)


def main(media, quality="-qh"):
    """Render every scene in its own process, join them, and save the last picture of each."""
    folder = HERE / "reports" / "video"
    folder.mkdir(exist_ok=True)
    for old in folder.glob("scene_*.png"):
        old.unlink()
    command = [
        sys.executable,
        "-W",
        "ignore",
        "-m",
        "manim",
        quality,
        "--disable_caching",
        "-v",
        "ERROR",
        "--progress_bar",
        "none",
        "--media_dir",
    ]
    jobs = [subprocess.Popen([*command, f"{media}/{name}", __file__, name]) for name in SCRIPT]
    if any([job.wait() for job in jobs]):
        raise RuntimeError("a scene failed to render")
    clips = [next(Path(media, name).glob(f"videos/explainer/*/{name}.mp4")) for name in SCRIPT]
    parts = Path(media) / "parts.txt"
    parts.write_text("".join(f"file '{clip}'\n" for clip in clips))
    ffmpeg = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error"]
    subprocess.run(
        [*ffmpeg, "-f", "concat", "-safe", "0", "-i", str(parts), "-c:v", "libx264", "-crf", "30", "-preset", "slow",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(folder / "explainer.mp4")],  # under 10 MB
        check=True,
    )
    stills = []
    for number, (name, clip) in enumerate(zip(SCRIPT, clips), 1):
        stills.append(folder / f"scene_{number:02d}_{name.lower()}.png")
        subprocess.run(
            [*ffmpeg, "-sseof", "-0.1", "-i", str(clip), "-update", "1", "-frames:v", "1", str(stills[-1])], check=True
        )
    storyboard(stills)
    readme_stills(stills)
    print(write_script(), "words")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as scratch:
        main(scratch, *sys.argv[1:])
