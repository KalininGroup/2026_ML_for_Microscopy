"""The sentences of a judge that judge_numbers.py has copied, in plain words. Its authors write for each other; the person at the microscope does
not know their words. The numbers stay the judge's. A sentence that is not here is shown as it is, and "take" and test_app.py name it."""
import functools, re

ODD = r"STAPLE|\bLOO\b|\bpure\b|consensus|truth|median|posterior|physics|\bpx\b|\bsoft|binary|fragment|calibrat|reference|classifier|appearance|non-crack|ranked|custom"  # words that no person should have to know
pc = lambda x, digits=0: f"{100 * float(x):.{digits}f}%"
ALWAYS, WHICH = " The tool knows no limits for this kind of object, so a person always decides.", " This does not say which of the two is right."
ONE, TWO = "There is only one mask, so there is nothing to compare it with.", "There are only two masks. Where they differ, the tool cannot be sure which one is right."
X, N = r"(\d[\d.]*\d|\d)", r"(\d+)"

WORDS = [(re.compile(a), b) for a, b in (
    (r"^1 mask of an object with no custom settings: .*?a person decides\.", lambda m: ONE + ALWAYS),
    (r"^2 masks of an object with no custom settings: .*?a person decides\.", lambda m: TWO + ALWAYS),
    (r"^\d+ masks of an object with no custom settings: .*?a person decides\.", lambda m: "The masks are only compared with each other." + ALWAYS),
    (r"^There is only one mask, so a person decides( \(.*?\))?\.", lambda m: ONE),
    (r"^There are only two masks, so a person decides( \(.*?\))?\.", lambda m: TWO),
    (r"There are fewer than three masks and no .*? loaded, so a person decides\.", lambda m: "There are fewer than three masks, so a person decides."),
    (r"^With \d+ masks, ordered by .*?\. (?=The best mask)", lambda m: ""),
    (rf"The best mask fits the image appearance best and matches the others on {X}% of pixels\. Of tested masks with that agreement, {N} in 100 were good\.", lambda m: f"The best mask agrees with the others in {m[1]}% of its pixels. Of the masks we tested that agreed as much, {m[2]} in 100 were good."),
    (rf"The best mask overlaps the others by {X} \(median\)\. Below {X} the tool asks you\.", lambda m: f"The best mask overlaps {pc(m[1])} with the others. Below {pc(m[2])} the tool asks you."),
    (rf"The best mask overlaps the others by {X} \(median\)\. The tool accepts from {X}\.", lambda m: f"The best mask overlaps {pc(m[1])} with the others. The tool accepts from {pc(m[2])}."),
    (rf"A simple classifier learned from this mask reproduced {X}% of it from the scan\.", lambda m: f"A simple program learned from this mask what each material looks like. From the image alone it could draw {m[1]}% of the mask again."),
    (rf"A balanced classifier learned from this mask alone reproduced {X}% of its contrast\.", lambda m: f"A simple program learned from this mask what each material looks like. From the image alone it found {m[1]}% of both again. With luck it would be 50%."),
    (rf"Reliability-weighted consensus \(LOO-STAPLE\) estimates (?:an )?overlap (?:of )?{X} .*?the other {N} masks.*?\)\.", lambda m: f"It overlaps {pc(m[1])} with the vote of the other {m[2]} masks."),
    (rf"(?:Soft o|O)verlap {X} with the image-[\w-]+ consensus of the other {N} masks.*?\)\.", lambda m: f"It overlaps {pc(m[1])} with the vote of the other {m[2]} masks."),
    (rf"Median overlap {X} with the other {N} masks(?: \(.*?\))?\.", lambda m: f"It overlaps {pc(m[1])} with the other {m[2]} masks."),
    (rf"Overlaps by {X} with the other mask(?: \(.*?\))?\.", lambda m: f"It overlaps {pc(m[1])} with the other mask." + WHICH),
    (rf"Matches the other mask on {X}% of pixels(?: \(.*?\))?\.", lambda m: f"{m[1]}% of its pixels are the same as in the other mask." + WHICH),
    (rf"On average, {X}% of its pixels match the other masks\.", lambda m: f"{m[1]}% of its pixels are the same as in the other masks."),
    (rf"Lamella fragmentation: {X}% lies outside its biggest piece\.", lambda m: f"The lamella is in pieces: {m[1]}% of it lies outside its biggest piece."),
    (rf"The lamella contains {N} non-crack interior hole pixels\.", lambda m: "The lamella has holes that are not marked as cracks."),
    (r"(\d+) of the (\d+) masks are copies of another and were judged once\.", lambda m: f"{m[1]} of the {m[2]} masks are copies of another one, and count once."),
)]


def say(text):
    for a, b in WORDS:
        text = a.sub(b, text)
    return text


def judge(theirs):
    """The same judge, with these words."""
    @functools.wraps(theirs)
    def ours(*a, **k):
        r = theirs(*a, **k); r["why"] = say(r["why"])
        for p in (p for m in r["masks"] for p in m["pillars"].values() if p):
            p["reason"] = say(p["reason"])
        return r
    ours.placeholder = False
    return ours
