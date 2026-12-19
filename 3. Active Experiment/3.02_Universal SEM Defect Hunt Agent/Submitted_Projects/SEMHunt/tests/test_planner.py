"""The description reader: from a task's text to a protocol of the toolbox (planner.py)."""
import json
import math
from pathlib import Path

import pytest

from semhunt import planner as pl

HERE = Path(__file__).parent
VARIANTS = json.loads((HERE / "data" / "brief_variants.json").read_text())      # written by a model that never saw the rules
BRIEFS = HERE.parent / "runs" / "briefs.json"                                    # the server's own texts (not in the repository)


def _ch(v, fields=True):
    ch = {"brief": v["text"]}
    if fields:
        ch.update(answer=v["answer"], specimen=v["specimen"])
    return ch


@pytest.mark.skipif(not BRIEFS.exists(), reason="the server's descriptions are not cached (runs/briefs.json)")
def test_the_servers_eighteen_descriptions_are_read_by_the_rules_alone():
    for cid, ch in json.loads(BRIEFS.read_text()).items():
        want = cid.split("hunt-")[1]
        assert pl.plan_from_words(ch).protocol == want
        p = pl.plan_from_words({"title": ch["title"], "brief": ch["brief"]})     # without the structured fields
        assert p.protocol == want and p.scale == 1.0


@pytest.mark.parametrize("fields", [True, False])
@pytest.mark.parametrize("name", ["brief_variants.json", "brief_variants_2.json"])
def test_the_rules_abstain_before_they_err(fields, name):
    right = 0
    variants = json.loads((HERE / "data" / name).read_text())       # the second set: 48 near misses among its 102
    for v in variants:
        p = pl.plan_from_words(_ch(v, fields))
        assert p.protocol in (None, v["task"]), v["text"]                        # never a wrong protocol, never a negative accepted
        right += p.protocol is not None
    assert right >= (28 if fields else 20)


def test_the_unit_asked_for_sets_the_factor():
    p = pl.plan_from_words({"brief": "Measure the angle between the pillar sidewall and the vertical in degrees.", "answer": "measure"})
    assert p.protocol == "cone-angle" and p.scale == pytest.approx(180 / math.pi)
    p = pl.plan_from_words({"brief": "Find the middle of a narrow crack in a gold contact pad. Report X and Y in micrometres, within 1.5 µm."})
    assert p.protocol == "pad-crack" and p.scale == 1e6 and p.tolerance == pytest.approx(1.5e-6)
    fmt = {"fields": [{"name": "x", "unit": "m"}, {"name": "y", "unit": "m"}], "tolerance": 1.5e-6, "tolerance_unit": "m"}
    p = pl.plan_from_words({"brief": "Find the middle of a narrow crack in a gold contact pad. Report X and Y in micrometres.", "answer_format": fmt})
    assert p.scale == 1.0 and any("answer format is followed" in n for n in p.notes)


def test_a_model_is_asked_only_when_the_rules_abstain_and_its_answer_is_checked():
    asked = []

    def ask(reply):
        def f(prompt):
            asked.append(prompt)
            return reply
        return f

    known = {"brief": "Find the centre of the large loose particle on the sample.", "answer": "locate"}
    assert pl.plan(known, ask=ask("{}")).source == "words" and not asked
    pt = {"brief": "Meça o diâmetro da partícula grande e solta, em metros.", "answer": "measure", "specimen": "varies"}
    p = pl.plan(pt, ask=ask('Here: {"protocol": "particle-size", "unit": "m", "reason": "diameter of the particle"}'))
    assert (p.protocol, p.source, len(asked)) == ("particle-size", "model", 1) and "9 protocols" in asked[0]
    # a 'locate' protocol for a 'measure' task, a protocol of another specimen, an invented name, no JSON: all refused
    assert pl.plan(pt, ask=ask('{"protocol": "particle-find"}')).protocol is None
    assert pl.plan({**pt, "specimen": "asic", "answer": "locate"}, ask=ask('{"protocol": "pad-crack"}')).protocol is None
    assert pl.plan(pt, ask=ask('{"protocol": "grating-pitch"}')).protocol is None
    assert pl.plan(pt, ask=ask("I think it is particle-size")).protocol is None
    assert pl.plan(pt, ask=ask('{"protocol": null, "reason": "not covered"}')).protocol is None


def test_a_task_outside_the_toolbox_has_no_plan():
    for text in ("Measure the pitch of the pillar grating in the test area beside the metalens.",
                 "Measure the width of one comb finger of the MEMS sensor.",
                 "Find the centre of a complete break in a wire on the second metal layer (M2)."):
        assert pl.plan_from_words({"brief": text}).protocol is None


def test_the_wider_toolbox_adds_five_measurements_and_takes_nothing_away():
    want = {"Measure the overall diameter of the metalens in metres, to within 2 %.": "lens-diameter",
            "Measure the width of a finger of the MEMS comb-drive sensor in metres.": "mems-width",
            "What is the pitch of the comb electrodes of the MEMS sensor? Answer in micrometres.": "mems-pitch",
            "Measure the period of the grating coupler teeth on the photonic chip, in nanometres.": "pic-grating-pitch",
            "Measure the distance between neighbouring turns of the waveguide spiral, in metres.": "pic-spiral-pitch",
            # near misses stay outside
            "Measure the pitch of the pillar grating on the test area beside the metalens, in metres.": None,
            "Report the diameter of one nano-pillar on the metalens in metres.": None,
            "Measure the spacing between two neighbouring M1 wires in the stepped window of the chip.": None,
            "Measure the width of a gap between two fingers of the MEMS sensor.": None}
    for text, protocol in want.items():
        assert pl.plan_from_words({"brief": text}, toolbox="all").protocol == protocol, text
        assert pl.plan_from_words({"brief": text}).protocol is None, text              # the nine alone cover none of these
    p = pl.plan_from_words({"brief": "What is the pitch of the comb electrodes of the MEMS sensor? Answer in micrometres."}, toolbox="all")
    assert p.scale == 1e6
    newly = {"lens-diameter", "mems-width"}
    for v in VARIANTS:                                    # the 95 variants: as before, except two outsiders now covered
        p = pl.plan_from_words({"brief": v["text"], "answer": v["answer"], "specimen": v["specimen"]}, toolbox="all")
        assert p.protocol in (None, v["task"]) or (v["task"] is None and p.protocol in newly), v["text"]
    assert pl.plan({"brief": "Miss den Durchmesser der Metalinse."}, toolbox="all",
                   ask=lambda prompt: '{"protocol": "lens-diameter", "unit": "m"}' if "lens-diameter" in prompt else "{}").protocol == "lens-diameter"


def test_every_protocol_the_reader_can_name_has_a_solver():
    from semhunt import harness
    from semhunt.tasks import ALL
    for key in list(pl.TOOLBOX) + list(pl.TOOLBOX_METROLOGY):
        assert key in ALL and callable(harness.solver_for(key)), key


def test_the_sixteen_measurement_briefs_each_name_their_own_protocol():
    """The descriptions of challenge 3.3 as the server gives them (16 Dec 2026); the id is not shown to the reader."""
    import json
    from pathlib import Path
    from semhunt import planner
    from semhunt.tasks import METROLOGY
    briefs = json.loads((Path(__file__).parent / "data" / "um_briefs.json").read_text())
    assert len(briefs) == 16
    for b in briefs:
        p = planner.plan_um_from_words({k: v for k, v in b.items() if k not in ("id", "title")})
        assert p.protocol == b["id"][len("um-"):], (b["id"], p.protocol, p.notes)
        assert p.protocol in METROLOGY and p.scale == 1.0
        # and without the structured specimen field: the words alone
        q = planner.plan_um_from_words({"brief": b["brief"]})
        assert q.protocol == p.protocol, (b["id"], q.protocol, q.notes)


def test_a_measurement_outside_the_sixteen_is_not_given_a_protocol():
    from semhunt import planner
    for brief in ("Measure the length of one electrode finger on the MEMS comb. Report the value in metres.",
                  "Count the teeth of the photonic grating coupler.",
                  "Measure the diameter of the ring resonator on the photonic chip. Report the value in metres.",
                  "Measure the width of an M5 track in the stepped passivation window."):
        assert planner.plan_um_from_words({"brief": brief}).protocol is None, brief


def test_the_measurement_reader_asks_a_model_only_when_the_rules_abstain_and_checks_its_answer():
    import json
    from semhunt import planner
    asked = []

    def ask(reply):
        def f(prompt):
            asked.append(prompt)
            return json.dumps(reply)
        return f

    # the server's own wording: the rules read it, nobody is asked
    p = planner.plan_um({"brief": "Measure the width of one electrode finger on the MEMS comb. Report the value in metres."}, ask=ask({}))
    assert p.protocol == "mems-width" and p.source == "words" and not asked
    # another language: the rules abstain, the model names the protocol and the unit
    de = {"brief": "Bestimmen Sie den Außendurchmesser der runden Metalinse in Mikrometern, auf 1 % genau.", "specimen": "metalens"}
    p = planner.plan_um(de, ask=ask({"protocol": "lens-diameter", "unit": "um", "tolerance_percent": 1, "reason": "outer diameter of the lens"}))
    assert (p.protocol, p.source, p.unit, p.scale) == ("lens-diameter", "model", "um", 1e6) and len(asked) == 1
    assert p.tolerance == 0.01 and p.tolerance_unit == "relative"
    # the model's answer is refused when it names a protocol for another chip, a ratio for a length, or nothing real
    for reply, why in (({"protocol": "asic-pad", "unit": "um"}, "works on asic"),
                       ({"protocol": "lens-period", "unit": "ratio"}, "gives a length"),
                       ({"protocol": "lens-height", "unit": "um"}, "is not a protocol")):
        q = planner.plan_um(de, ask=ask(reply))
        assert q.protocol is None and any(why in n for n in q.notes), (reply, q.notes)
    # no answer at all, or a model that says null: no protocol, and the run is not opened
    assert planner.plan_um(de, ask=lambda prompt: "I am not sure").protocol is None
    assert planner.plan_um(de, ask=ask({"protocol": None})).protocol is None
    assert planner.plan_um(de, model=False).protocol is None


def test_the_model_is_told_about_all_sixteen_measurements():
    from semhunt import planner
    from semhunt.tasks import METROLOGY
    assert set(planner.TOOLBOX_UM) == set(METROLOGY) == set(planner.UM_SPECIMEN)
    prompt = planner.um_model_prompt({"brief": "Use one metrology algorithm across all 16 tasks. Measure X. The microscope starts far away."})
    assert all(f"- {k}:" in prompt for k in METROLOGY) and "starts far" not in prompt and "Measure X." in prompt


@pytest.mark.parametrize("name", ["um_brief_variants.json", "um_brief_variants_2.json"])
def test_the_measurement_rules_abstain_before_they_err(name):
    """Rewordings, translations and measurements outside the sixteen, written by a model that never saw the rules:
    the rules may abstain (the model is asked then), but must never name a wrong protocol."""
    from semhunt import planner
    path = HERE / "data" / name
    if not path.exists():
        pytest.skip(f"{name} not in this checkout")
    items = json.loads(path.read_text())
    right = 0
    for it in items:
        p = planner.plan_um_from_words({"brief": it["text"], "specimen": it.get("specimen"), "answer": it.get("answer")})
        assert p.protocol in (None, it["task"]), (it["task"], p.protocol, it["text"])
        right += p.protocol is not None
        if p.protocol and it["unit"] in ("um", "nm", "mm"):
            assert p.scale == planner.UNIT_SCALE[it["unit"]], it["text"]
    assert right >= len(items) // 5
