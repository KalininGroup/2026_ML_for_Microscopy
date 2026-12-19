"""Which skill goes to which role, and when (T7). The mapping lives in skills/manifest.json.

  always     role -> skill names, sent with every model call of that role
  on_demand  skill name -> trigger, pushed by code when the trigger holds after the last logbook row
  b3_only    skill names only track B3 loads (Task 12 wires them; here they only count as named)

check_skills runs before every track: a listed file that is missing, or a skill file that no entry
names, stops the loop, so a new skill can never be silently left out.
"""

import json
import os

MANIFEST = "manifest.json"
NOT_SKILLS = {"README.md"}


def load_manifest(skills_dir: str) -> dict:
    path = os.path.join(skills_dir, MANIFEST)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no {MANIFEST} in {skills_dir}: every skills folder needs one (see skills/README.md)")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _named(manifest):
    names = [n for role in manifest.get("always", {}).values() for n in role]
    names += list(manifest.get("on_demand", {}))
    names += list(manifest.get("b3_only", []))
    return list(dict.fromkeys(names))


def check_skills(manifest: dict, skills_dir: str) -> list[str]:
    """Problems with the wiring, empty when every listed file exists and every skill file is listed."""
    named = _named(manifest)
    problems = [f"{n}.md is in {MANIFEST} but not in {skills_dir}" for n in named
                if not os.path.isfile(os.path.join(skills_dir, f"{n}.md"))]
    files = sorted(f for f in os.listdir(skills_dir) if f.endswith(".md") and f not in NOT_SKILLS)
    problems += [f"{f} is in {skills_dir} but no entry of {MANIFEST} names it" for f in files
                 if f[:-3] not in named]
    problems += [f"{n}: unknown trigger {t!r} (known: {', '.join(TRIGGERS)})"
                 for n, t in manifest.get("on_demand", {}).items() if t not in TRIGGERS]
    return problems


def _with_verdict(rows):
    return [r for r in rows if isinstance(r.get("verdict"), dict) and "verdict" in r["verdict"]]


TRIGGERS = {
    "run_ok": lambda rows, tries: bool(rows) and rows[-1].get("status") == "ok",
    "run_failed": lambda rows, tries: bool(rows) and rows[-1].get("decision") == "failed",
    "two_without_gain": lambda rows, tries: (
        len(v := _with_verdict(rows)) >= 2
        and all(r["verdict"]["verdict"] in ("refuted", "inconclusive") for r in v[-2:])
        and tries - len(rows) > 1),
    "one_run_left": lambda rows, tries: tries - len(rows) == 1,
}


def due_skills(rows: list[dict], tries: int, manifest: dict | None = None) -> list[str]:
    """On-demand skill names whose trigger holds after the last row, in manifest order."""
    if manifest is None:
        from mh3.agent.loop import SKILLS
        manifest = load_manifest(SKILLS)
    return [name for name, trigger in manifest["on_demand"].items() if TRIGGERS[trigger](rows, tries)]
