"""From a task description to a plan: which protocol of the toolbox answers it, and in which unit.

The solver's protocols are fast scripts; until now the protocol was taken from the task's id. The challenge says the
agent "receives a task description": this module reads that description (``challenge(id)``: title, brief, specimen,
answer format) and chooses the protocol from it. The choice is made BEFORE the run is opened, so it costs no counted
time.

Two readers, used in this order (``plan``):

1. ``plan_from_words``: rules over the description's words and the structured fields. No network, no model, a few
   microseconds. It is built to abstain: it returns a protocol only when exactly one protocol's target and asked
   quantity are named and nothing in the text contradicts it.
2. ``plan_with_model``: a language model is given the toolbox and the description and answers with JSON. It is asked
   only when the rules abstain (other wording, another language). Its answer is checked against the structured
   fields before it is believed.

If neither names a protocol the plan's ``protocol`` is None and the runner does not open the run: a scoring attempt
is not spent on a task the toolbox does not cover.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field

from .tasks import ALL, TASKS

# What each protocol finds or measures, where, and the limits it was validated in. The model reads this text; the
# rules below encode the same thing as word patterns.
TOOLBOX = {
    "particle-find": "POSITION of the center of the one large loose particle (several um across) lying somewhere on "
                     "the specimen surface, any specimen.",
    "particle-size": "DIAMETER of the one large loose particle (several um across) lying on the specimen surface.",
    "pad-crack": "POSITION of the middle of a narrow crack (a dark slot, 15 to 35 um long) in one of the gold bond "
                 "pads of the SOI MEMS sensor.",
    "gap-particle": "POSITION of a sub-micrometer particle sitting in a gap between the comb fingers (electrodes) of "
                    "the SOI MEMS sensor.",
    "track-crack": "POSITION of a complete break (open circuit) in a wire of metal layer 4 (M4) in the stepped window "
                   "of the ASIC chip. Only M4.",
    "track-short": "POSITION of a metal particle that bridges (shorts) two neighboring wires of metal layer 3 (M3) "
                   "in the stepped window of the ASIC chip. Only M3.",
    "patch-etched": "POSITION of the center of a square region of the metalens where the film and the pillars are both "
                    "missing (over-etched, bare substrate).",
    "patch-unetched": "SIDE LENGTH of a square region of the metalens that was left unetched (flat film, no pillars).",
    "cone-angle": "ANGLE between the pillar sidewall and the vertical (taper, half-angle of the cone), measured on "
                  "the test grating beside the metalens. Validated for pillars 0.6 um tall, 3 to 16 degrees.",
}
# Five measurements beyond challenge 3.2 (solvers/metrology.py), offered with ``toolbox="all"``.
TOOLBOX_METROLOGY = {
    "lens-diameter": "DIAMETER of the whole metalens (the disc of pillars, 250 to 500 um across). Not the diameter of one pillar.",
    "mems-pitch": "PITCH (period) of the comb electrodes (fingers) of the SOI MEMS sensor.",
    "mems-width": "WIDTH of one comb electrode (finger) of the SOI MEMS sensor. Not the width of a gap.",
    "pic-grating-pitch": "PITCH (period) of the teeth of the grating coupler of the photonic chip. Not the pillar grating of the metalens.",
    "pic-spiral-pitch": "PITCH of the buried waveguide spiral of the photonic chip: the distance between neighboring turns.",
}
SPECIMEN = {"lens-diameter": "metalens", "mems-pitch": "soimems", "mems-width": "soimems", "pic-grating-pitch": "photonic",
            "pic-spiral-pitch": "photonic", "particle-find": None, "particle-size": None, "pad-crack": "soimems", "gap-particle": "soimems",
            "track-crack": "asic", "track-short": "asic", "patch-etched": "metalens", "patch-unetched": "metalens",
            "cone-angle": "metalens"}

UNIT_SCALE = {"m": 1.0, "mm": 1e3, "um": 1e6, "nm": 1e9, "rad": 1.0, "deg": 180.0 / math.pi, "mrad": 1e3}
_UNIT_WORDS = (("um", r"micro\s?met(?:re|er)s?|microns?|[µμu]m"), ("nm", r"nano\s?met(?:re|er)s?|nm"),
               ("mm", r"milli\s?met(?:re|er)s?|mm"), ("mrad", r"milliradians?|mrad"), ("m", r"met(?:re|er)s?|m"),
               ("deg", r"degrees?|deg|°"), ("rad", r"radians?|rad"))


@dataclass
class Plan:
    protocol: str | None                 # a key of TASKS, or None: nothing in the toolbox answers this description
    source: str                          # "words", "model" or "id"
    confidence: float = 0.0
    unit: str = "SI"                     # unit the answer is asked in
    scale: float = 1.0                   # the protocol's SI answer is multiplied by this before it is sent
    tolerance: float | None = None
    tolerance_unit: str | None = None
    notes: list = field(default_factory=list)
    scores: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------------------------------------- words

def _has(text: str, pattern: str) -> bool:
    return re.search(pattern, text, re.I) is not None


PARTICLE = r"\bparticles?\b|\bparticulate|\bdebris\b|\bcontaminant|\bcontamination\b|\bspecks?\b|\bgrains?\b|\bbeads?\b|\bspheres?\b|\bforeign (?:body|object|matter|material)|\bblob\b|\bnodule|\bfragment"
CRACK = r"\bcrack|\bfracture|\bfissure|\bsplit\b|\bslit\b|\bslot\b|\brupture"
PAD = r"\bpads?\b|\bbond(?:ing)? (?:area|site|land)|\bcontact (?:area|land|patch)"
GAP = r"\bgaps?\b|\bfingers?\b|\bcomb\b|\belectrodes?\b|\binterdigit"
WIRE = r"\bwires?\b|\btracks?\b|\btraces?\b|\blines?\b|\binterconnects?\b|\bconductors?\b|\bmetal(?:lisation|lization)?\b"
OPEN = r"\bbreak|\bbroken\b|\bopen\b|\binterrupt|\bdiscontinu|\bsever|\bcut\b|\bgap in (?:a|the) (?:wire|track|trace|line)"
SHORT = r"\bshort|\bbridg|\bconnects?\b|\bconnecting\b|\bjoins?\b|\bjoining\b|\blinks?\b|\blinking\b"
M4 = r"\bM4\b|\bfourth\b|\b4th\b|\blayer 4\b|\bmetal[- ]?4\b"
M3 = r"\bM3\b|\bthird\b|\b3rd\b|\blayer 3\b|\bmetal[- ]?3\b"
OTHER_LAYER = r"\bM[125-9]\b|\bfirst metal|\bsecond metal|\bfifth metal|\blayer [125]\b|\bmetal[- ]?[125]\b"
SQUARE = r"\bsquare|\bpatch|\bregion\b|\barea\b|\bzone\b|\bwindow\b"
MISSING = r"\bmissing\b|\babsent\b|\bbare\b|\bstripped\b|\bremoved\b|\bgone\b|\bover-?etch|\betched away|\bno film\b|\black(?:s|ing)?\b"
UNETCHED = r"\bunetched\b|\bun-etched\b|\bnot etched\b|\bunpatterned\b|\bflat film\b|\bno pillars\b|\bwithout pillars\b|\bunder-?etch|\bblank film|\bfailed to etch|\bintact film"
ANGLE = r"\bangle\b|\btaper|\bslope\b|\binclination\b|\bdraft\b|\bsidewall"
DIAMETER = r"\bdiameter\b|\bsize\b|\bhow (?:big|large|wide)\b|\bwidth\b|\bacross\b"
SIDE = r"\bside\b|\bedge length\b|\bside length\b|\blength of (?:one |a |each )?(?:side|edge)"
# quantities no protocol measures: their presence as the asked quantity is a reason to abstain
FOREIGN = (r"\bpitch\b|\bperiod\b|\bspacing\b|\bdistance between\b", r"\bheight of\b|\bhow (?:tall|high|thick|deep)\b|\bthickness\b|\bdepth\b",
           r"\bcount (?:the|all|how)\b|\bnumber of\b|\bhow many\b",
           r"\blength of the (?:crack|slot|break|wire|finger)", r"\bwidth of (?:a|an|the|one|each) (?:\w+ )?(?:finger|wire|track|gap|electrode|line|crack|pad)",
           r"\bdiameter of (?:a|an|the|one|each) (?:\w+ )?(?:pillar|lens|metalens|post)", r"\barea of\b", r"\broughness\b", r"\b(?:find|locate|position of)\b[^.]*\bscratch",
           # a contrast the rules cannot follow ("not the large one", "rather than the test area"): left to the model
           r"\bnot (?:the|in|on|a|an)\b|\bignor(?:e|ing)\b|\bskip(?:ping)?\b|\brather than\b|\binstead of\b")
# words that say the particle is not the large loose one, the gap particle is elsewhere, the angle is another one
NOT_THE_LARGE = r"\bsmall(?:est|er)?\b|\btiny\b|\bsub-?micro|\bstuck\b|\battached\b|\badher"
NOT_IN_GAP = r"\bproof mass\b|\bon top of\b|\bsprings?\b|\banchors?\b|\bpads?\b"
NOT_THE_WALL_ANGLE = r"\bhorizontal\b|\bsubstrate plane\b|\binside the lens\b|\bwithin the lens\b|\blens disc itself\b"


def _other_height(text: str) -> bool:
    """A pillar height is stated and it is not the 0.6 um the cone protocol was built for."""
    for m in re.finditer(r"(\d+(?:[.,]\d+)?)\s*(µm|μm|um|nm|micro\w+|nano\w+)\s+(?:tall|high)\b", text, re.I):
        v = float(m.group(1).replace(",", ".")) * (1e-3 if m.group(2).lower().startswith("n") else 1.0)
        if abs(v - 0.6) > 0.01:
            return True
    return False


def _unit_in(text: str) -> str | None:
    """Unit the answer is asked in: 'in meters', 'report ... in um', 'degrees'."""
    for unit, words in _UNIT_WORDS:
        if re.search(r"\b(?:in|as)\s+(?:the\s+)?(?:%s)(?![\w])" % words, text, re.I):
            return unit
    return None


def _tolerance_in(text: str):
    m = re.search(r"(?:within|±|\+/-|to)\s*(\d+(?:[.,]\d+)?)\s*(%s)(?![\w])" % "|".join(w for _, w in _UNIT_WORDS[:3]), text, re.I)
    if m:
        unit = next(u for u, w in _UNIT_WORDS[:3] if re.fullmatch(w, m.group(2), re.I))
        return float(m.group(1).replace(",", ".")) / UNIT_SCALE[unit], "m"
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:%|per ?cent)", text, re.I)
    if m:
        return float(m.group(1).replace(",", ".")) / 100.0, "relative"
    return None, None


def task_text(ch: dict) -> str:
    """The description's task-defining part: the title and the brief up to the sentences about the starting state."""
    brief = str(ch.get("brief") or ch.get("text") or "")
    brief = re.split(r"\s*The stage starts\b", brief)[0]
    title = re.sub(r"^\s*(?:Practice|Scoring)[^·]*·\s*", "", str(ch.get("title") or ""))
    return (title + ". " + brief).strip(". ").strip()


def _answer_kind(ch: dict, text: str) -> str | None:
    kind = ch.get("answer") or (ch.get("answer_format") or {}).get("type")
    if kind in ("locate", "measure"):
        return kind
    measure = _has(text, r"\bmeasure|\bdetermine the (?:size|diameter|angle|length|side)|\bwhat is the|\bhow (?:big|large|wide|long|steep)")
    locate = _has(text, r"\bfind\b|\blocate\b|\bposition\b|\bwhere\b|\bcoordinates?\b|\bstage x\b|\bcentre on\b|\bcenter on\b|\bpinpoint")
    return "measure" if measure and not locate else "locate" if locate and not measure else None


PITCH = r"\bpitch\b|\bperiod\b|\bperiodicity\b|\bspacing\b|\bdistance between\b"
COMB = r"\bfingers?\b|\bcomb\b|\belectrodes?\b"
# with the wider toolbox, the asked quantity a protocol measures is no longer foreign to it (indices into FOREIGN)
_OWN_FOREIGN = {"lens-diameter": (5,), "mems-pitch": (0,), "mems-width": (4,), "pic-grating-pitch": (0,), "pic-spiral-pitch": (0,)}


def plan_from_words(ch: dict, toolbox: str = "hunt") -> Plan:
    text = task_text(ch)
    kind = _answer_kind(ch, text)
    specimen = ch.get("specimen") if ch.get("specimen") in ("soimems", "asic", "metalens", "photonic") else None
    notes: list = []
    h = lambda p: _has(text, p)
    particle, on_chip = h(PARTICLE), h(WIRE) and (h(M3) or h(M4) or h(OTHER_LAYER) or h(r"\bchip\b|\basic\b"))
    in_gap = h(GAP) and h(r"\bgaps?\b|\bbetween\b") and (h(r"\bmems\b|\bsensor\b|\bcomb\b|\bfingers?\b|\belectrodes?\b"))
    s = {
        "particle-find": particle and not on_chip and not in_gap and not h(SHORT) and not h(NOT_THE_LARGE) and kind != "measure",
        "particle-size": particle and h(DIAMETER) and not on_chip and not in_gap and not h(NOT_THE_LARGE) and kind != "locate",
        "pad-crack": h(CRACK) and h(PAD) and not h(r"\balumini?um\b|\bASIC\b") and kind != "measure",
        "gap-particle": particle and in_gap and not h(NOT_IN_GAP) and kind != "measure",
        "track-crack": h(OPEN) and h(WIRE) and h(M4) and not h(M3) and kind != "measure",
        "track-short": h(SHORT) and h(WIRE) and h(M3) and not h(M4) and kind != "measure",
        "patch-etched": h(MISSING) and h(r"\bpillars?\b|\bfilm\b|\bposts?\b") and not h(UNETCHED) and kind != "measure",
        "patch-unetched": h(UNETCHED) and (h(SIDE) or h(SQUARE)) and kind != "locate",
        "cone-angle": h(ANGLE) and h(r"\bpillars?\b|\bposts?\b|\bcolumns?\b") and not h(NOT_THE_WALL_ANGLE)
                      and not h(r"\bwaveguides?\b|\bphotonic\b|\bcoupler\b|\bfingers?\b|\bpads?\b|\bwires?\b|\btracks?\b")
                      and not _other_height(text) and kind != "locate",
    }
    if toolbox == "all":
        pic = specimen == "photonic" or h(r"\bphotonic\b|\bPIC\b|\bcoupler\b|\bwaveguides?\b")
        s.update({
            "lens-diameter": h(r"\bdiameter\b|\bhow (?:wide|large|big)\b|\bacross\b") and h(r"\b(?:meta)?lens\b") and not particle
                             and not h(r"\b(?:nano-?)?pillars?\b|\bposts?\b") and kind != "locate",
            "mems-pitch": h(PITCH) and h(COMB) and not h(M3) and not h(M4) and not h(OTHER_LAYER) and not pic and kind != "locate",
            "mems-width": h(r"\bwidth\b|\bhow wide\b") and h(COMB) and not h(r"\bwidth of (?:a |the |one |each )?gap|\bgap width") and not particle and kind != "locate",
            "pic-grating-pitch": h(PITCH) and h(r"\bgrating\b|\bteeth\b|\bcoupler\b") and pic and not h(r"\bpillars?\b|\b(?:meta)?lens\b|\bspiral\b") and kind != "locate",
            "pic-spiral-pitch": h(PITCH) and h(r"\bspiral\b") and kind != "locate",
        })
    if h(r"\bangle\b|\borientation\b|\bdegrees?\b|\bradians?\b"):       # a position is never an angle
        for k in ("particle-find", "pad-crack", "gap-particle", "track-crack", "track-short", "patch-etched"):
            s[k] = False
    hits = [k for k, v in s.items() if v and (specimen is None or SPECIMEN[k] in (None, specimen))]
    # a named specimen rules out the 'any specimen' particle protocols only when a protocol of that specimen also fits
    if len(hits) > 1 and specimen:
        own = [k for k in hits if SPECIMEN[k] == specimen]
        hits = own or hits
    own = _OWN_FOREIGN.get(hits[0], ()) if len(hits) == 1 else ()
    foreign = [p for i, p in enumerate(FOREIGN) if h(p) and i not in own]
    if h(OTHER_LAYER) and not (h(M3) or h(M4)):
        foreign.append("a metal layer other than M3 and M4")
    plan = Plan(None, "words", scores={k: bool(v) for k, v in s.items()})
    if len(hits) == 1 and not foreign and kind is not None:
        plan.protocol, plan.confidence = hits[0], 1.0
    else:
        plan.notes.append("abstained: " + ("no protocol's target is named" if not hits else
                                           "more than one protocol fits: " + ", ".join(hits) if len(hits) > 1 else
                                           "the answer kind is not clear" if kind is None else
                                           "the text asks for something outside the toolbox (%s)" % "; ".join(map(str, foreign))))
    _units(plan, ch, text)
    return plan


def _units(plan: Plan, ch: dict, text: str) -> None:
    """Unit and tolerance. The structured answer format wins over the text where it names a unit."""
    fmt = ch.get("answer_format") or {}
    units = {f.get("unit") for f in fmt.get("fields") or []}
    asked = _unit_in(text)
    if units and units <= {"m", "rad"}:
        plan.unit = units.pop()
        if asked and asked != plan.unit:
            plan.notes.append(f"the text asks for {asked}, the answer format for {plan.unit}: the answer format is followed")
    elif asked:
        plan.unit = asked
    if plan.protocol:
        angle = plan.protocol == "cone-angle"
        if plan.unit in UNIT_SCALE and (plan.unit in ("rad", "deg", "mrad")) == angle:
            plan.scale = UNIT_SCALE[plan.unit]
        elif plan.unit != "SI":
            plan.notes.append(f"unit '{plan.unit}' does not fit the protocol's quantity: sent in SI")
    plan.tolerance, plan.tolerance_unit = fmt.get("tolerance"), fmt.get("tolerance_unit")
    if plan.tolerance is None:
        plan.tolerance, plan.tolerance_unit = _tolerance_in(text)
    if plan.protocol and plan.tolerance is not None:
        ref = ALL[plan.protocol].tolerance
        if plan.tolerance < 0.5 * ref:
            plan.notes.append("the tolerance asked (%.3g) is under half of the one the protocol was validated at (%.3g)" % (plan.tolerance, ref))
    m = re.search(r"pillars? (?:are|is|stand)\s*(\d+(?:\.\d+)?)\s*(?:[µμu]m|micro)", text, re.I)
    if plan.protocol == "cone-angle" and m and abs(float(m.group(1)) - 0.6) > 0.01:
        plan.notes.append("pillar height %s um: the cone protocol was validated at 0.6 um only" % m.group(1))


# ---------------------------------------------------------------------------------------------------------- model

SYSTEM = ("You route inspection tasks for a scanning electron microscope to measurement protocols. Answer with one "
          "JSON object and nothing else.")


def model_prompt(ch: dict, toolbox: str = "hunt") -> str:
    box = {**TOOLBOX, **(TOOLBOX_METROLOGY if toolbox == "all" else {})}
    tools = "\n".join(f"- {k}: {v}" for k, v in box.items())
    desc = {k: ch.get(k) for k in ("title", "brief", "text", "specimen", "answer") if ch.get(k)}
    desc["brief"] = task_text(ch) if ch.get("brief") else desc.get("brief")
    return (
        f"A microscope agent has these {len(box)} protocols. Each does exactly one thing:\n" + tools + "\n\n"
        "Task description (any language):\n" + json.dumps({k: v for k, v in desc.items() if v}, ensure_ascii=False, indent=1) + "\n\n"
        "Decide which ONE protocol produces exactly the answer this task asks for. The protocol must measure the same "
        "quantity on the same structure; a task that asks for a quantity no protocol lists (for example a count, a "
        "height, a thickness, the length of a crack, the diameter of one pillar), or for a metal layer a protocol does "
        "not cover, has NO protocol even if it mentions the same objects. When in doubt answer null: a wrong protocol wastes the "
        "single attempt.\n"
        'Reply with JSON: {"protocol": "<one of the names above>" or null, "unit": "m"|"mm"|"um"|"nm"|"rad"|"deg" '
        '(the unit the task asks the answer in), "reason": "<one sentence>"}')


def ask_claude_cli(prompt: str, system: str = SYSTEM, model: str | None = None, timeout: float = 120.0) -> str:
    """One question to a Claude model through the ``claude`` command line (no tools, no session kept)."""
    exe = shutil.which("claude")
    if exe is None:
        raise RuntimeError("the 'claude' command is not installed")
    model = model or os.environ.get("SEMHUNT_PLANNER_MODEL", "sonnet")
    with tempfile.TemporaryDirectory() as cwd:
        r = subprocess.run([exe, "-p", "--model", model, "--tools", "", "--strict-mcp-config", "--no-session-persistence",
                            "--output-format", "json", "--system-prompt", system],
                           input=prompt, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    if r.returncode != 0:
        raise RuntimeError("claude: " + (r.stderr or r.stdout)[-300:])
    return str(json.loads(r.stdout).get("result", ""))


def plan_with_model(ch: dict, ask=None, toolbox: str = "hunt") -> Plan:
    """``ask``: any function prompt -> reply text (default: the ``claude`` command line)."""
    text = task_text(ch)
    plan = Plan(None, "model")
    try:
        reply = (ask or ask_claude_cli)(model_prompt(ch, toolbox))
        m = re.search(r"\{.*\}", reply, re.S)
        ans = json.loads(m.group(0)) if m else {}
    except Exception as e:
        plan.notes.append(f"the model gave no usable answer: {type(e).__name__}: {str(e)[:160]}")
        _units(plan, ch, text)
        return plan
    name, kind = ans.get("protocol"), _answer_kind(ch, text)
    plan.notes.append("model: " + str(ans.get("reason", ""))[:240])
    known = ALL if toolbox == "all" else TASKS
    if name in known:
        spec = known[name]
        specimen = ch.get("specimen") if ch.get("specimen") in ("soimems", "asic", "metalens", "photonic") else None
        if kind is not None and spec.answer != kind:
            plan.notes.append(f"refused: '{name}' gives a '{spec.answer}' answer, the task wants '{kind}'")
        elif specimen and SPECIMEN[name] not in (None, specimen):
            plan.notes.append(f"refused: '{name}' works on {SPECIMEN[name]}, the task's specimen is {specimen}")
        else:
            plan.protocol, plan.confidence = name, 0.8
    elif name is not None:
        plan.notes.append(f"refused: '{name}' is not a protocol")
    _units(plan, ch, text)
    if plan.unit == "SI" and ans.get("unit") in UNIT_SCALE and plan.protocol:      # the text's unit, read by the model
        angle = plan.protocol == "cone-angle"
        if (ans["unit"] in ("rad", "deg", "mrad")) == angle:
            plan.unit, plan.scale = ans["unit"], UNIT_SCALE[ans["unit"]]
    return plan


# ---------------------------------------------------------------------------------- the sixteen measurements (3.3)

UM_START = r"\s*The (?:microscope|stage|instrument) starts\b"
UM_PREAMBLE = r"^\s*Use one metrology algorithm across all \d+ tasks\.\s*"
UM_SPECIMEN = {"mems-width": "soimems", "mems-pitch": "soimems", "mems-gap": "soimems", "tilt-height": "soimems",
               "lens-diameter": "metalens", "lens-period": "metalens", "lens-pillar-diameter": "metalens",
               "pic-grating-pitch": "photonic", "pic-grating-duty": "photonic", "pic-spiral-pitch": "photonic", "pic-cladding": "photonic",
               "asic-pad": "asic", "asic-m1-width": "asic", "asic-m2-width": "asic", "asic-m3-width": "asic", "asic-m4-width": "asic"}
_LAYER = {1: r"\bM1\b|\bfirst (?:metal|band|layer)\b|\bmetal[- ]?1\b|\blayer 1\b", 2: r"\bM2\b|\bsecond (?:metal|band|layer)\b|\bmetal[- ]?2\b|\blayer 2\b",
          3: r"\bM3\b|\bthird (?:metal|band|layer)\b|\bmetal[- ]?3\b|\blayer 3\b", 4: r"\bM4\b|\bfourth (?:metal|band|layer)\b|\bmetal[- ]?4\b|\blayer 4\b"}


def _first(text: str, pattern: str) -> int:
    m = re.search(pattern, text, re.I)
    return m.start() if m else 10 ** 9


def um_text(ch: dict) -> str:
    """What a 3.3 description asks for: the brief without its preamble and without the sentences on the start."""
    brief = re.sub(UM_PREAMBLE, "", str(ch.get("brief") or ch.get("text") or ""))
    return re.split(UM_START, brief)[0].strip()


def plan_um_from_words(ch: dict) -> Plan:
    """The protocol for one of the sixteen measurements of challenge 3.3, from its description (not from its id).

    The rules ask first what kind of quantity is wanted (a height, a ratio, a pitch, a gap, a diameter, a width, a
    side) and then on what; the specimen named in the structured part of the description must agree."""
    text = um_text(ch)
    h = lambda p: _has(text, p)
    specimen = ch.get("specimen") if ch.get("specimen") in ("soimems", "asic", "metalens", "photonic") else None
    mems = h(r"\bMEMS\b|\bcomb\b|\belectrodes?\b|\bfingers?\b")
    pitch = h(r"\bpitch\b|\bperiod\b|\bspacing\b|\bcentre-to-centre\b|\bcenter-to-center\b|\bdistance between\b|\brepeat distance\b")
    width = h(r"\bwidth\b|\bhow wide\b|\blinewidths?\b|\bline width\b")
    ratio = h(r"\bratio\b|\bfraction\b|\bdimensionless\b|\bdivide[ds]?\b|\bquotient\b|\bproportion\b|\bduty\b|\bfill (?:factor|fraction)\b")
    # a description that asks for a count, an angle or a diagonal is asking for something no protocol gives
    other = h(r"\bcount\b|\bhow many\b|\bnumber of\b|\bangle\b|\bslope\b|\btaper\b|\bdiagonal\b|\binverse\b|\breciprocal\b")
    layers = [n for n, pat in _LAYER.items() if h(pat)]
    # Each line: the quantity and the structure must both be named, and no word may point at a neighboring quantity
    # (the wider gap, a groove, a spring, the passivation opening...). Anything less is left to the model or refused.
    s = {
        "tilt-height": mems and h(r"\bheight\b|\bhow (?:tall|high)\b|\bthickness\b") and not ratio and not width and not pitch
                       and not h(r"\bgaps?\b|\bprojected height\b|\bapparent\b|\buncorrected\b|\bsprings?\b|\bpads?\b|\bmass\b"),
        "pic-cladding": h(r"\bcladding\b") and ratio and h(r"\bheights?\b") and h(r"\boxide wall\b") and h(r"\bnitride\b|\bblock\b")
                        and _first(text, r"\boxide wall\b") < _first(text, r"\bnitride\b|\bblock\b"),
        "pic-grating-duty": h(r"\bduty\b|\bfill factor\b") and h(r"\bgrating\b|\bteeth\b|\btooth\b|\bcoupler\b")
                            and not h(r"\bgrooves?\b|\btrench(?:es)?\b|\bgaps?\b|\bspaces?\b"),
        "pic-grating-pitch": pitch and h(r"\bgrating\b|\bteeth\b|\bcoupler\b") and not ratio and not width
                             and not h(r"\bspiral\b|\bgrooves?\b|\btrench(?:es)?\b|\bgaps?\b|\bedge-to-edge\b"),
        "pic-spiral-pitch": pitch and h(r"\bspiral\b|\bturns?\b") and not ratio and not width
                            and not h(r"\bgaps?\b|\bedge[- ]to[- ]edge\b|\bdiameter\b|\blength\b|\bheater (?:width|track)\b"),
        "mems-gap": mems and h(r"\bgaps?\b") and h(r"\bnarrow(?:er|est)?\b|\bsmall(?:er|est)\b|\bminimum\b") and not pitch and not ratio
                    and not h(r"\bheight\b|\bwide(?:r|st)?\b|\blarge(?:r|st)\b|\bbigger\b|\bmaximum\b"),
        "mems-pitch": mems and pitch and h(r"\bmoving\b|\bmovable\b|\bmobile\b") and h(r"\bskip|\bignor|\bomit|\bnot count|\bleav\w+ out")
                      and not ratio and not width and not h(r"\bheight\b|\bnarrower\b|\bgaps?\b|\bto the (?:\w+ )?fixed\b"),
        "mems-width": mems and width and h(r"\bfingers?\b|\belectrodes?\b") and not pitch and not ratio
                      and not h(r"\bgaps?\b|\bheight\b|\bsprings?\b|\bbeams?\b|\bsuspension\b|\bshuttle\b|\bmass\b|\banchors?\b|\bpads?\b|\blength\b|\bhow long\b"),
        "lens-pillar-diameter": h(r"\bdiameter of (?:a |an |one |the |each )?(?:single |individual )?(?:\w+ )?(?:nano-?)?(?:pillar|post)\b(?!-)|\bpillar(?:'s)? (?:top )?diameter\b")
                                and h(r"\btop\b|\bupper\b") and not pitch and not ratio
                                and not h(r"\bouter\b|\boutside\b|\boverall\b|\bwhole\b|\bbase\b|\bbottom\b|\bfoot\b|\bheight\b|\binside the\b|\bwithin the\b|\bradius\b"),
        "lens-diameter": h(r"\bdiameter of the (?:\w+ )*?(?:meta)?lens\b|\b(?:meta)?lens(?:'s)? (?:outside |outer )?diameter\b")
                         and h(r"\boutside\b|\bouter\b|\boverall\b|\bwhole\b|\bentire\b") and not pitch and not ratio
                         and not h(r"\b(?:single|one|a|each|individual) (?:nano-?)?(?:pillar|post)\b|\btest (?:field|lattice|array)\b|\btop diameter\b|\bradius\b"),
        "lens-period": pitch and h(r"\blattice\b|\brows?\b") and h(r"\bsquare\b|\btest\b|\buniform\b") and not mems and not ratio and not width
                       and not h(r"\bgrating coupler\b|\bteeth\b|\bspiral\b|\bdiameter\b|\bgaps?\b|\bedge[- ]to[- ]edge\b"),
        "asic-pad": h(r"\bpads?\b") and h(r"\bside\b") and h(r"\bfull\b|\bwhole\b|\bentire\b|\bcomplete\b|\bincluding\b") and not layers and not ratio
                    and not pitch and not h(r"\bopening\b|\bexposed\b|\bthickness\b|\bonly the\b"),
        **{f"asic-m{n}-width": layers == [n] and width and h(r"\btracks?\b|\bwires?\b|\blines?\b") and not pitch and not ratio
                               and not h(r"\bM[5-9]\b|\bpoly(?:silicon)?\b|\bthickness\b|\b(?:whole|entire|overall|full|total)\b|\bwidth of the (?:M\d )?band\b|\blength\b|\bhow long\b")
           for n in _LAYER},
    }
    if other:
        s = {k: False for k in s}
    hits = [k for k, v in s.items() if v and (specimen is None or UM_SPECIMEN[k] == specimen)]
    plan = Plan(None, "words", scores={k: bool(v) for k, v in s.items()})
    if len(hits) == 1:
        plan.protocol, plan.confidence = hits[0], 1.0
    else:
        plan.notes.append("abstained: " + ("no protocol's quantity is named" if not hits else "more than one protocol fits: " + ", ".join(hits)))
    fmt = ch.get("answer_format") or {}
    plan.tolerance, plan.tolerance_unit = fmt.get("tolerance"), fmt.get("tolerance_unit")
    if plan.tolerance is None:
        plan.tolerance, plan.tolerance_unit = _tolerance_in(text)
    asked = "ratio" if h(r"\bdimensionless\b|\bratio\b") else _unit_in(text)
    plan.unit = asked or "SI"
    if asked not in (None, "m", "rad", "ratio"):
        plan.scale = UNIT_SCALE[asked]
        plan.notes.append(f"the description asks for {asked}: the SI answer is multiplied by {plan.scale:g}")
    return plan


# What each of the sixteen protocols measures, as told to the model when the rules abstain. Each line names the one
# quantity, the structure, and the neighboring quantities the protocol does NOT give.
TOOLBOX_UM = {
    "mems-width": "WIDTH of one electrode finger of the MEMS comb (across the finger). Not its length, not its height, not a gap.",
    "mems-pitch": "CENTER-TO-CENTER DISTANCE between two adjacent MOVING fingers of the MEMS comb (the fixed finger between "
                  "them is skipped). Not the distance from a moving finger to the fixed finger next to it.",
    "mems-gap": "WIDTH OF THE NARROWER of the two gaps on either side of a moving MEMS finger. Not the wider gap.",
    "tilt-height": "TRUE HEIGHT (thickness, base to top) of a MEMS electrode finger, corrected for the tilt of the view.",
    "lens-diameter": "OUTSIDE DIAMETER of the whole circular metalens. Not the diameter of one pillar.",
    "lens-period": "ROW SPACING (lattice period along a principal axis) of the uniform square lattice of pillars in the test "
                   "field beside the metalens. Not the diagonal spacing, not the gap between pillars.",
    "lens-pillar-diameter": "TOP DIAMETER of one pillar in the uniform test field beside the metalens. Not its base "
                            "diameter, height or sidewall angle.",
    "pic-grating-pitch": "PITCH (center to center) of adjacent teeth of the grating coupler of the photonic chip.",
    "pic-grating-duty": "DUTY CYCLE of the grating coupler of the photonic chip: width of a raised (unetched) tooth divided by "
                        "the pitch, a ratio. Not the groove (gap) fraction, not the tooth width in meters.",
    "pic-spiral-pitch": "CENTER-TO-CENTER SPACING of adjacent turns of the buried spiral waveguide under the metal heater of "
                        "the photonic chip. Not the width of the waveguide, not the gap between turns.",
    "pic-cladding": "RATIO of the oxide wall height to the silicon nitride waveguide block height in the cladding window of "
                    "the photonic chip, both measured from the buried oxide. Not either height alone, not the inverse ratio.",
    "asic-pad": "FULL SIDE LENGTH of one square aluminum bond pad of the ASIC chip, including the metal under the "
                "passivation. Not the passivation opening alone, not the diagonal, not the pad pitch.",
    "asic-m1-width": "WIDTH of a track of metal layer 1 (M1) in the stepped passivation window of the ASIC chip.",
    "asic-m2-width": "WIDTH of a track of metal layer 2 (M2) in the stepped passivation window of the ASIC chip.",
    "asic-m3-width": "WIDTH of a track of metal layer 3 (M3) in the stepped passivation window of the ASIC chip.",
    "asic-m4-width": "WIDTH of a track of metal layer 4 (M4) in the stepped passivation window of the ASIC chip.",
}
UM_RATIO = ("pic-grating-duty", "pic-cladding")


def um_model_prompt(ch: dict) -> str:
    tools = "\n".join(f"- {k}: {v}" for k, v in TOOLBOX_UM.items())
    desc = {k: ch.get(k) for k in ("specimen", "answer") if ch.get(k)}
    desc["brief"] = um_text(ch)
    return (
        f"A microscope agent has these {len(TOOLBOX_UM)} measurement protocols. Each gives exactly one quantity:\n" + tools + "\n\n"
        "Task description (any language):\n" + json.dumps(desc, ensure_ascii=False, indent=1) + "\n\n"
        "Decide which ONE protocol gives exactly the quantity this task asks for, on the same structure. A task that asks "
        "for any other quantity (a count, a length, an angle, a depth, a thickness of a film, a different gap, a different "
        "metal layer, a spacing where the protocol gives a width, the inverse or the complement of a ratio) has NO protocol, "
        "even if it names the same structure. When in doubt answer null: a wrong protocol wastes the single attempt.\n"
        'Reply with JSON: {"protocol": "<one of the names above>" or null, "unit": "m"|"mm"|"um"|"nm"|"ratio" '
        '(the unit the task asks the answer in), "tolerance_percent": <number or null>, "reason": "<one sentence>"}')


def plan_um_with_model(ch: dict, ask=None) -> Plan:
    """One question to a language model for a 3.3 description the rules did not read. Its answer is used only if the
    protocol exists, works on the specimen the description names, and gives the kind of value asked for (a length or
    a ratio)."""
    text = um_text(ch)
    plan = Plan(None, "model")
    try:
        reply = (ask or ask_claude_cli)(um_model_prompt(ch))
        m = re.search(r"\{.*\}", reply, re.S)
        ans = json.loads(m.group(0)) if m else {}
    except Exception as e:
        plan.notes.append(f"the model gave no usable answer: {type(e).__name__}: {str(e)[:160]}")
        return plan
    name, unit = ans.get("protocol"), ans.get("unit")
    plan.notes.append("model: " + str(ans.get("reason", ""))[:240])
    specimen = ch.get("specimen") if ch.get("specimen") in ("soimems", "asic", "metalens", "photonic") else None
    asked = "ratio" if _has(text, r"\bdimensionless\b|\bratio\b") else _unit_in(text)       # the text's own unit, when it is in English
    asked = asked or (unit if unit in ("m", "mm", "um", "nm", "ratio") else None)
    if name is None:
        pass
    elif name not in TOOLBOX_UM:
        plan.notes.append(f"refused: '{name}' is not a protocol")
    elif specimen and UM_SPECIMEN[name] != specimen:
        plan.notes.append(f"refused: '{name}' works on {UM_SPECIMEN[name]}, the task's specimen is {specimen}")
    elif asked is not None and (asked == "ratio") != (name in UM_RATIO):
        plan.notes.append(f"refused: '{name}' gives a {'ratio' if name in UM_RATIO else 'length'}, the task asks for {asked}")
    else:
        plan.protocol, plan.confidence = name, 0.8
    fmt = ch.get("answer_format") or {}
    plan.tolerance, plan.tolerance_unit = fmt.get("tolerance"), fmt.get("tolerance_unit")
    if plan.tolerance is None:
        plan.tolerance, plan.tolerance_unit = _tolerance_in(text)
    if plan.tolerance is None and isinstance(ans.get("tolerance_percent"), (int, float)):
        plan.tolerance, plan.tolerance_unit = float(ans["tolerance_percent"]) / 100.0, "relative"
    plan.unit = asked or "SI"
    if asked in ("mm", "um", "nm"):
        plan.scale = UNIT_SCALE[asked]
        plan.notes.append(f"the description asks for {asked}: the SI answer is multiplied by {plan.scale:g}")
    return plan


def plan_um(ch: dict, model: bool = True, ask=None) -> Plan:
    """The plan for a 3.3 description: the rules first, one model call when they abstain."""
    p = plan_um_from_words(ch)
    if p.protocol or not model:
        return p
    q = plan_um_with_model(ch, ask)
    q.notes = ["words " + n for n in p.notes] + q.notes
    q.scores = p.scores
    return q


def plan(ch: dict, model: bool = True, ask=None, toolbox: str = "hunt") -> Plan:
    """The plan for a task description: the rules first, the model when they abstain.
    ``toolbox``: "hunt" (the nine protocols of challenge 3.2) or "all" (with the five measurements of metrology.py)."""
    p = plan_from_words(ch, toolbox)
    if p.protocol or not model:
        return p
    q = plan_with_model(ch, ask, toolbox)
    q.notes = ["words " + n for n in p.notes] + q.notes
    q.scores = p.scores
    return q


if __name__ == "__main__":
    # python -m semhunt.planner "Measure the width of one electrode finger..."  [--hunt] [--no-model] [--specimen asic]
    import argparse
    ap = argparse.ArgumentParser(description="Name the protocol for a task description (3.3 measurements by default).")
    ap.add_argument("text"); ap.add_argument("--hunt", action="store_true", help="the nine defect hunts of 3.2 instead")
    ap.add_argument("--no-model", action="store_true"); ap.add_argument("--specimen", default=None)
    a = ap.parse_args()
    ch = {"brief": a.text, "specimen": a.specimen}
    p = plan(ch, model=not a.no_model) if a.hunt else plan_um(ch, model=not a.no_model)
    print(json.dumps({k: v for k, v in p.as_dict().items() if k != "scores"}, ensure_ascii=False, indent=1))
