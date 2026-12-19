"""What the person should see next, and why. All rules are here, and the page only shows what comes out, so there are not two versions of them.

Asked each time the person is free, with everything that waits at that moment: in a lab the images never stop coming, so there is no finished list to sort."""
import bisect, time
import numpy as np
from PIL import Image

TURN = 5      # every fifth image is the one that has waited longest, so nothing waits for ever. A guess, not tested
ALIKE = .85   # two images this much alike show the same scene (as in shared/splits/lamella_split.json)


def scored(c, ours):
    """Can its score be compared with that of another image? Only with our own judge and one mask. With more, the score is a place among the masks of one image."""
    return ours and c["status"] == "done" and "problem" not in c and len(c["masks"]) == 1


def group(c):
    """Scores are only compared between masks of the same model, by the same judge."""
    return c["object"], *c["classes"], c["masks"][0]["source"], c["judge"]


def doubt(c):
    """Without a score to compare: how much of the image is in doubt. The area of the sure places first, and after those the images without any. One that could
    not be judged comes last."""
    if c["status"] == "failed" or not c["order"]:
        return -1
    places, size = c["masks"][c["order"][0]]["flags"], c["size"][0] * c["size"][1] * c["slices"]
    area = lambda some: sum(f["size"] for f in some) / size
    sure = area([f for f in places if f.get("sure")])
    return 1 + sure if sure else area(places)


def order(waiting, ours):
    """(all that waits, the worst first; why the first one). Images of different kinds (another model, or more masks) take turns by their place among their own
    kind, as their numbers mean different things. What could not be judged comes last."""
    kinds, out, why = {}, [], {}
    for c in waiting:
        kinds.setdefault(("failed",) if doubt(c) < 0 else ("score", *group(c)) if scored(c, ours) else ("doubt",), []).append(c)
    for kind, some in kinds.items():
        worth = {"score": lambda c: c["masks"][0]["rank_score"], "doubt": lambda c: -doubt(c), "failed": lambda c: 0}[kind[0]]
        some.sort(key=lambda c: (worth(c), c.get("at", 0), c["id"]))
        out += [(kind[0] == "failed", n / len(some), kind, c["id"]) for n, c in enumerate(some)]
        shown = kind[0] == "score" and some[0]["masks"][0]["quality"] is not None  # else the page has no number to show, and a word about a score would puzzle
        why[kind[0]] = {"score": "Lowest score" if shown else "Looks worst", "doubt": "Biggest doubts", "failed": ""}[kind[0]] if worth(some[0]) < worth(some[-1]) else ""
    return [id for *_, id in sorted(out)], (why.get("score") or why.get("doubt") or "") if len(kinds.keys() - {("failed",)}) == 1 else ""


def choose(waiting, turn, ours, alike=0):
    """(all that waits, the next one first, and why that one). turn: how many times the person has decided. alike: a function that says how many of the others
    look like this one. The reason is only said when it is true, and empty when there is nothing to say."""
    if not waiting:
        return [], ""
    queue, why = order(waiting, ours)
    oldest = min(waiting, key=lambda c: (c.get("at", 0), c["id"]))["id"]
    if turn % TURN == TURN - 1 and len(queue) > 1:
        queue.remove(oldest)
        queue.insert(0, oldest)
        why = "Waited longest"
    more = alike(next(c for c in waiting if c["id"] == queue[0])) if alike else 0
    return queue, ". ".join(filter(None, [why, more and f"{more} more like it"]))


SEEN, SLACK, ALARM = 10, .15, 1.5


def drop(cases, ours):
    """Do the last images that came in look worse than those before? (the first of them, when it came), or None. For each new image: which share of the earlier
    ones of its kind scores lower? In a steady stream that is a half on average. What lies below adds up, less some slack, and at a limit it is called a drop. It
    is over when the sum is back at 0. Needs no limit for the score itself. In 100 steady streams it was wrong in 2 to 8, and it found 5 to 8 of 10 drops."""
    kinds, found = {}, None
    for c in sorted((c for c in cases if scored(c, ours)), key=lambda c: (c.get("at", 0), c["id"])):
        kinds.setdefault(group(c), []).append(c)
    for some in kinds.values():
        before, total, first, called = [], 0, None, False
        for n, c in enumerate(some):
            score = c["masks"][0]["rank_score"]
            if n >= SEEN:
                share = (bisect.bisect_left(before, score) + bisect.bisect_right(before, score)) / 2 / n
                new = max(0, round(total + .5 - share - SLACK, 9))
                first, called = (None if not new else first if total else c), bool(new) and (called or new >= ALARM)
                total = new
            bisect.insort(before, score)
        if called and (not found or first.get("at", 0) > found.get("at", 0)):
            found = first
    return found and (found["id"], found.get("at", 0))


def tiny(picture):
    """What an image looks like in small, to compare it with others: 1 is the same."""
    small = np.asarray(picture.convert("L").resize((64, 48)), np.float32).ravel()
    small -= small.mean()
    return small / max(np.linalg.norm(small), 1e-9)


def leads(c, said):
    """After a person accepted this image, may others that look like it be shown in one overview? Only if they took the mask that the tool put first, as it
    came. A correction, another mask or a sent back one says that the tool was wrong about this scene, and that never spreads."""
    return said.get("outcome") == "accept" and not said.get("corrected") and not said.get("like") and said.get("mask") == c["order"][0]


# One overview for all images that look like one that was just accepted: each with its best mask, and the person takes out what looks wrong. So nothing is
# accepted that nobody looked at. Measured with one mask for each lamella image and a simulated person: docs/what-it-cannot-do.md.
# With two or more masks, and for other objects, it was NOT measured. Volumes have no overview, as one slice does not show the mask
class Scenes:
    """Which flat images show the same scene. From the small pictures in the results folder, a few at a time, as the page asks every second and must not wait."""
    def __init__(self, folder):
        self.folder, self.kept = folder, {}

    def look(self, cases, seconds=.05):
        until = time.monotonic() + seconds
        for c in cases:
            if c["status"] != "done" or c["slices"] != 1:  # one that is still being judged has no judge either
                continue
            key = c["files"], c["judge"]
            if self.kept.get(c["id"], (None,))[0] == key:
                continue
            if time.monotonic() > until:
                break
            try:
                with Image.open(self.folder / f"{c['file']}.webp") as picture:
                    self.kept[c["id"]] = key, tiny(picture)
            except (OSError, ValueError):  # it is being judged again this moment
                pass

    def like(self, c, others):
        """Those of the others that show the same scene as this one. Each is compared with this one only, and not with one that looks like it."""
        mine = self.kept.get(c["id"], (None,))
        if mine[0] != (c["files"], c["judge"]):
            return []
        there = [x for x in others if x["id"] != c["id"] and self.kept.get(x["id"], (None,))[0] == (x["files"], x["judge"])]
        return [x["id"] for x, same in zip(there, np.stack([self.kept[x["id"]][1] for x in there]) @ mine[1] >= ALIKE) if same] if there else []
