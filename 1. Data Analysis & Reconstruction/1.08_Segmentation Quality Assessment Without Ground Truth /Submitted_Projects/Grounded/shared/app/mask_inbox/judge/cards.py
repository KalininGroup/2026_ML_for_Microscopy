"""What was measured with a judge, as the tables of the page "What it cannot do". The numbers are in the card.json of each judge, and nowhere else.
"uv run shared/app/judge_numbers.py measure v7" writes them, and "own" is written by hand, as that test needs the models we trained."""
import re

HOW, OWN = "[How good the judge is]", "[The judge with other models]"  # the paragraphs of the page that start so are replaced
THEIRS = "The judge in use is not one that comes with the tool, so there are no numbers for it here."
KINDS = {"lamella": ("Lamella", "image"), "vesicle": ("Vesicles", "volume"), "placenta": ("Placenta", "volume")}


def plural(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"


def how(card):
    """The table of one judge, and what else was found on the same images."""
    all_, none = card.get("measured") or {}, "Not measured"
    cell = lambda k, say: say(all_[k], KINDS[k][1]) if k in all_ else none
    share = lambda m, n: n and f"{n} of {m['images']}" + (f" ({100 * n / m['images']:.0f}%)" if m["images"] > 20 else "") or "None"
    rows = {"": lambda m, w: "", "**Tested on**": lambda m, w: f"{plural(m['images'], w)}, {m['masks']} masks each",
            "**Accepted without a person**": lambda m, w: share(m, m["accepted"]),
            "**Bad masks among those**": lambda m, w: f"{m['bad']} of {m['accepted']}" + (f" ({100 * m['bad'] / m['accepted']:.0f}%)" if m["accepted"] > 20 else "") if m["bad"] else "None",
            "**Sent back for a new image or mask**": lambda m, w: share(m, m["back"]),
            "**Order of the masks,** 0 is chance and 1 is perfect": lambda m, w: f"{m['order']:.2f}" if "order" in m else "See below"}
    table = ["| " + " | ".join(["", *(k[0] for k in KINDS.values())]).strip() + " |", "|---" * (len(KINDS) + 1) + "|"] + [f"| {name} | " + " | ".join(cell(k, say) for k in KINDS) + " |" for name, say in rows.items() if name]
    out = [f"These are the numbers for the judge the tool uses now, {card['name']}. {card.get('how', '')}".strip(), "\n".join(table)]
    if m := all_.get("lamella"):
        out.append(f"For lamellae, a mask counts as bad if more than {m['line']}% of its pixels are wrong (worse than three quarters of the challenge masks)."
                   + (f" None of the accepted masks had more than 1% wrong." if not m["far"] else f" {m['far']} of the accepted masks had more than 1% wrong.")
                   + f" Adding a proofread mask alongside the three model masks, the tool ranked it first in {100 * m['first'] / m['images']:.0f}% of images (chance is 25%).")
        if "first_16" in m:
            out.append(f"In 16-bit images, the tool ranked the proofread mask first in {m['first_16'][0]} of {m['first_16'][1]}.")
    if card.get("note"):
        out.append(card["note"])
    if len(deep := [k for k in ("vesicle", "placenta") if k in all_]) and all("given" in all_[k] for k in deep):
        out.append("For volumes, a mask counts as bad if it overlaps with the reference mask by less than " + " or ".join(f"{all_[k]['line']:.2f} ({KINDS[k][0].lower()})" for k in deep) + ". Across all challenge volumes, including unlabelled ones, the tool accepted "
                   + " and ".join(f"{all_[k]['given'][0]} of {all_[k]['given'][1]} ({KINDS[k][0].lower()})" for k in deep) + ".")
    return "\n\n".join(out)


def own(card, load):
    """The same on masks from other models. A judge that was not tried on them shows what was found with the one before it."""
    last = card
    while not last.get("own") and last.get("before"):
        last = load(last["before"])
    if not last.get("own"):
        return "This was not measured for the judge that the tool uses now."
    held = [KINDS[k][0].lower().replace("lamella", "lamellae") for k in KINDS if k in last["holds"]]
    not_ = [KINDS[k][0].lower().replace("lamella", "lamellae") for k in KINDS if k not in last["holds"]]
    prefix = "" if last is card else f"Measured on {last['name']}, which shares the same auto-accept thresholds as {card['name']}. "
    extra = f"{card['own_so_far']} " if last is not card and card.get("own_so_far") else ""
    if held and not_:
        verdict = f"Thresholds transferred cleanly for {' and '.join(held)}, while {' and '.join(not_)} need spot-checking on new models."
    elif not_:
        verdict = f"Auto-accept thresholds for {' and '.join(not_)} need spot-checking on new models."
    else:
        verdict = "Auto-accept thresholds transferred cleanly across all three."
    return "\n\n".join([f"{prefix}{extra}{verdict}".strip(),
                        "\n".join(["| In Balanced mode | Accepted without a person | Bad masks among those |", "|---|---|---|", *(f"| {' | '.join(row)} |" for row in last["own"])])])


def fill(text, card, load):
    """The page with the numbers of this judge. card: None for a judge from outside, which has none here."""
    for mark, say in ((HOW, lambda: how(card)), (OWN, lambda: own(card, load))):
        text = re.sub(rf"^{re.escape(mark)}.*$", lambda _: say() if card else THEIRS, text, count=1, flags=re.M)
    return text
