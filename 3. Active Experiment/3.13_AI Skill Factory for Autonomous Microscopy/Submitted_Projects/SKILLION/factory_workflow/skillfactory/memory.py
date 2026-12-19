"""Block `memory`: lessons.md, the factory's shared intuition. Read before every draft (Global + task section),
up to 3 lessons appended after every evaluation, tagged with where they came from. Lessons tagged [seed] are
written by the team (decision 0005: presented runs use only those).

Each line carries an id and a vote counter (decision 0016, after ACE and ReasoningBank):
    - [tag] {L12 +2/-1} text                   live lesson
    - [tag] {L12 +0/-2 retired} text           kept for the record, no longer shown to Claude
Claude cites the (at most 3) ids that drove its change (<used>L3 L12</used>). After the evaluation, the per-seed
results are compared with the previous evaluated iteration on the seeds both played (same start: the start Z is fixed
per seed); with at least MIN_PAIRED common seeds, each cited lesson gets +1 if more of them pass, -1 if fewer (no vote
otherwise). Only cited task lessons are voted on: [seed] and Global lessons never are. A lesson whose votes reach
minus - plus >= RETIRE_AT is retired (decision 0017)."""
from __future__ import annotations

import re

from . import bus, config

TEMPLATE = "# Lessons\n\n## Global\n\n" + "".join("## %s\n\n" % t for t in config.TASKS)
RETIRE_AT = 2            # minus - plus at which a learned lesson is retired
MIN_PAIRED = 4           # common seeds needed to vote (smoke-only iterations share only 2)
MAX_USED = 3             # cited ids kept per answer
NEAR_DUP = 0.9           # share of the shorter lesson's words found in the other: duplicate (same section, >= 8 words)

_LINE = re.compile(r"^- \[(?P<tag>[^\]]*)\] (?:\{(?P<id>L\d+) \+(?P<up>\d+)/-(?P<down>\d+)(?P<ret> retired)?\} )?"
                   r"(?P<text>.*)$")
_last_ids: dict[str, list[str]] = {}


def _fmt(tag, lid, up, down, retired, text):
    return "- [%s] {%s +%d/-%d%s} %s" % (tag, lid, up, down, " retired" if retired else "", text)


def _parse(line):
    m = _LINE.match(line)
    if not m:
        return None
    return {"tag": m["tag"], "id": m["id"], "up": int(m["up"] or 0), "down": int(m["down"] or 0),
            "retired": bool(m["ret"]), "text": m["text"]}


def _text():
    """The file, with an id given to every lesson line that has none (old format), written back if changed."""
    if not config.LESSONS.exists():
        config.LESSONS.write_text(TEMPLATE)
    text = config.LESSONS.read_text()
    ids = [int(x) for x in re.findall(r"\{L(\d+) ", text)]
    nxt, out, changed = (max(ids) + 1 if ids else 1), [], False
    for line in text.splitlines():
        p = _parse(line)
        if p and p["id"] is None:
            line = _fmt(p["tag"], "L%d" % nxt, 0, 0, False, p["text"])
            nxt, changed = nxt + 1, True
        out.append(line)
    if changed:
        text = "\n".join(out) + "\n"
        config.LESSONS.write_text(text)
    return text


def _sections(text):
    p = re.split(r"^## (.+)$", text, flags=re.M)
    return {p[i].strip(): p[i + 1] for i in range(1, len(p) - 1, 2)}


def relevant(task: str, seed_only: bool = False) -> str:
    """Global + task lessons for the prompt, retired ones left out; remembers the ids shown (last_ids)."""
    s = _sections(_text())
    shown = []

    def pick(body):
        keep = []
        for l in body.strip().splitlines():
            p = _parse(l)
            if not p or p["retired"] or (seed_only and p["tag"] != "seed"):
                continue
            shown.append(p["id"])
            keep.append(l)
        return "\n".join(keep)
    out = ("Lessons (cite the ids you apply in <used>; {Lnn +up/-down} = how often citing it went with a better / "
           "worse result).\nGlobal lessons:\n%s\nLessons for %s:\n%s"
           % (pick(s.get("Global", "")) or "(none)", task, pick(s.get(task, "")) or "(none yet)"))
    _last_ids[task] = shown
    bus.emit("memory", "prompt", "lessons", n=len(shown))
    return out


def last_ids(task: str) -> list[str]:
    return list(_last_ids.get(task, []))


def _words(t):
    return set(re.findall(r"[a-z0-9]+", t.lower()))


def add(task: str, lesson: str, scope: str, tag: str):
    lesson = " ".join(lesson.split())
    if not lesson:
        return
    text = _text()
    head = "Global" if scope == "global" else task
    w = _words(lesson)
    for l in _sections(text).get(head, "").splitlines():
        p = _parse(l)
        o = _words(p["text"]) if p else set()
        if p and (p["text"] == lesson or (min(len(w), len(o)) >= 8
                                          and len(w & o) / min(len(w), len(o)) >= NEAR_DUP)):
            bus.status("memory", "ok", "duplicate of %s: not added" % p["id"])
            return
    m = re.search(r"^## %s\s*$" % re.escape(head), text, flags=re.M)
    if not m:
        text = text.rstrip() + "\n\n## %s\n" % head
        m = re.search(r"^## %s\s*$" % re.escape(head), text, flags=re.M)
    nxt = re.search(r"^## ", text[m.end():], flags=re.M)
    pos = m.end() + (nxt.start() if nxt else len(text) - m.end())
    ids = [int(x) for x in re.findall(r"\{L(\d+) ", text)]
    lid = "L%d" % (max(ids) + 1 if ids else 1)
    config.LESSONS.write_text(text[:pos].rstrip() + "\n" + _fmt(tag, lid, 0, 0, False, lesson) + "\n"
                              + ("\n" if nxt else "") + text[pos:])
    bus.status("memory", "ok", "+1 lesson %s (%s)" % (lid, head))


def vote(ids, delta: int) -> list[str]:
    """+1 / -1 on the given lesson ids; returns the ids retired by this vote."""
    ids = set(ids)
    if not ids or delta == 0:
        return []
    out, retired, section = [], [], None
    for line in _text().splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
        p = _parse(line)
        # [seed] and Global lessons are never voted on: they are team-curated or instrument facts (analysis 16 Dec)
        if p and p["id"] in ids and not p["retired"] and p["tag"] != "seed" and section != "Global":
            p["up" if delta > 0 else "down"] += 1
            if p["tag"] != "seed" and p["down"] - p["up"] >= RETIRE_AT:
                p["retired"] = True
                retired.append(p["id"])
            line = _fmt(p["tag"], p["id"], p["up"], p["down"], p["retired"], p["text"])
        out.append(line)
    config.LESSONS.write_text("\n".join(out) + "\n")
    bus.status("memory", "ok", "vote %+d on %s%s" % (delta, ",".join(sorted(ids)),
                                                       "; retired " + ",".join(retired) if retired else ""))
    return retired
