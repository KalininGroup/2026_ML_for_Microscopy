# -*- coding: utf-8 -*-
"""Scene-description helpers shared by the script parts.

Narration markers {name} time-stamp the word that follows them; {pause:3} inserts a silent
"Think..." gap. Visual items appear at their marker ("at"); acts (HL, UL, BOX, STRIKE) fire at theirs.
"""


def B(text, at=None):
    return {"t": "B", "text": text, "at": at}


def Eq(tex, at=None, px=None):
    parts = tex if isinstance(tex, list) else [tex]
    norm = []
    for p in parts:
        if isinstance(p, tuple) and len(p) == 2 and isinstance(p[0], str):
            norm.append((p[0], p[1]))
        else:
            norm.append((p, None))
    return {"t": "E", "parts": norm, "at": at, "px": px}


def MS(label, rows, right=""):
    return ("matrix", label, tuple(tuple(r) for r in rows), right)


def Row(*parts, at=None, px=None):
    """Equation line mixing matrices and tex; a part may be (spec, own marker)."""
    norm = []
    for p in parts:
        if isinstance(p, tuple) and len(p) == 2 and not (isinstance(p[0], str) and p[0] == "matrix"):
            norm.append((p[0], p[1]))
        else:
            norm.append((p, None))
    return {"t": "E", "parts": norm, "at": at, "px": px}


def C(*eqs):
    return {"t": "C", "items": list(eqs)}


def A(fn, ev=None, cont=None, at=None, **kw):
    return {"t": "A", "fn": fn, "ev": ev or {}, "cont": cont, "at": at, "kw": kw}


def F(name, at=None):
    return {"t": "F", "name": name, "at": at}


def Tip(text, at=None, label="Key idea"):
    return {"text": text, "at": at, "label": label}


def HL(target, at):
    return {"k": "hl", "target": target, "at": at}


def UL(target, at):
    return {"k": "ul", "target": target, "at": at}


def BOX(target, at):
    return {"k": "box", "target": target, "at": at}


def STRIKE(target, at):
    return {"k": "strike", "target": target, "at": at}


def FLY(src, dst, at, color=None, px=None):
    """src: 'e2.3', 'b1:words', or (anim id, fx, fy, tex) for a label inside an animation."""
    return {"k": "fly", "src": src, "dst": dst, "target": dst, "at": at, "color": color, "px": px}


CUR = {"mod": 0, "badge": "★", "foot": ""}


def problem(mod, badge, foot):
    CUR.update(mod=mod, badge=badge, foot=foot)


def scene(title, say, L=(), R=(), acts=(), tip=None, tag=None, split=0.5, chap=None):
    return dict(kind="content", mod=CUR["mod"], badge=CUR["badge"], foot=CUR["foot"], title=title, say=say,
                L=list(L), R=list(R), acts=list(acts), tip=tip, tag=tag, split=split, plain=False, chap=chap)


def check(title, say, **kw):
    d = scene(title, say, **kw)
    d["kind"] = "check"
    d["plain"] = True
    return d


def section(badge, kicker, title, say, goals, chap):
    return dict(kind="section", mod=CUR["mod"], badge=badge, kicker=kicker, foot=CUR["foot"], title=title,
                say=say, goals=goals, tag=None, chap=chap)


def title_card(title, subtitle, say, small="", dur=None, chap=None):
    return dict(kind="title", mod=0, badge="", foot="", title=title, subtitle=subtitle, say=say, small=small,
                dur=dur, chap=chap)
